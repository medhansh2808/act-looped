"""Read the official ABC 30 Hz aligned episode export."""

from bisect import bisect_right
from collections import OrderedDict
import hashlib
from itertools import accumulate
import json
from pathlib import Path

import av
import numpy as np
import torch
from torch.nn.functional import interpolate, pad
from torch.utils.data import Dataset

from .archive import indexed_episodes

STATE = "observation.state"
ACTION = "action"
PAD = "action_is_pad"
DIM = 14
CAMERAS = ("top", "left", "right")


def image_key(camera):
    return f"observation.images.{camera}"


def episode_files(root, split, domain):
    index_path = root / "archive_index.json"
    if index_path.is_file():
        yield from indexed_episodes(index_path, split, domain)
    else:
        folder = root / f"{split}_{domain}"
        for path in sorted(folder.glob("*/episode_metadata.json")):
            yield (
                path.parent.name, path, path.with_name("states_actions.bin"),
                path.with_name("combined_camera-images-rgb.mp4"),
            )


class Episodes(Dataset):
    def __init__(self, root, split, config):
        self.cameras = config["cameras"]
        self.chunk = config["chunk"]
        self.records = []
        self.videos = OrderedDict()
        digest = hashlib.sha256()
        for episode, path, table, video in episode_files(root, split, config.get("data_domain", "real")):
            metadata_bytes = path.read_bytes()
            metadata = json.loads(metadata_bytes)
            if metadata.get("task_name") != config["task"]:
                continue
            names = metadata["cameras"]
            aliases = {name: name for name in names}
            if "top" not in aliases and {"top_left", "top_right"}.issubset(names):
                eye = hashlib.sha1(episode.encode()).digest()[0] % 2
                aliases["top"] = ("top_left", "top_right")[eye]
            if not set(self.cameras).issubset(aliases):
                print(f"Skipping {episode}: camera streams {names}", flush=True)
                continue
            positions = [names.index(aliases[camera]) for camera in self.cameras]
            raw = table.read_bytes()
            rows = np.frombuffer(raw, dtype="<f8").reshape(-1, 2 * DIM).astype(np.float32)
            if not len(rows) or len(rows) != int(metadata.get("num_steps", len(rows))) or not np.isfinite(rows).all():
                raise ValueError(f"{episode}: invalid state/action data")
            digest.update((episode + "\n").encode())
            digest.update(hashlib.sha256(metadata_bytes).digest())
            digest.update(hashlib.sha256(raw).digest())
            size = video.stat().st_size if isinstance(video, Path) else video.size
            digest.update(f"{size}\n".encode())
            self.records.append((episode, rows, video, positions, len(names)))
        if not self.records:
            raise ValueError(f"No {split} episodes for {config['task']!r} with {self.cameras} in {root}")
        self.ends = list(accumulate(len(record[1]) for record in self.records))
        self.signature = digest.hexdigest()
        self.ids = {record[0] for record in self.records}

    def __len__(self):
        return self.ends[-1]

    def statistics(self):
        sums = np.zeros(2 * DIM, dtype=np.float64)
        squares = np.zeros_like(sums)
        for _, rows, *_ in self.records:
            values = rows.astype(np.float64)
            sums += values.sum(axis=0)
            squares += np.square(values).sum(axis=0)
        mean = sums / len(self)
        std = np.sqrt(np.maximum(squares / len(self) - np.square(mean), 1e-8))
        return {
            "state_mean": torch.tensor(mean[:DIM], dtype=torch.float32),
            "state_std": torch.tensor(std[:DIM], dtype=torch.float32),
            "action_mean": torch.tensor(mean[DIM:], dtype=torch.float32),
            "action_std": torch.tensor(std[DIM:], dtype=torch.float32),
        }

    def read_frame(self, path, index, frame_count):
        if path in self.videos:
            container, stream, source = self.videos.pop(path)
        else:
            source = None if isinstance(path, Path) else path.open()
            try:
                container = av.open(str(path)) if source is None else av.open(source, format="mp4")
                try:
                    stream = container.streams.video[0]
                    stream.codec_context.thread_count = 1
                    if stream.average_rate != 30 or (stream.frames and stream.frames != frame_count):
                        raise ValueError(f"{path}: expected {frame_count} frames at 30 fps")
                except BaseException:
                    container.close()
                    raise
            except BaseException:
                if source is not None:
                    source.close()
                raise
            if len(self.videos) >= 8:
                _, (old, _, old_source) = self.videos.popitem(last=False)
                old.close()
                if old_source is not None:
                    old_source.close()
        self.videos[path] = container, stream, source
        pts = (stream.start_time or 0) + round(index / (30 * stream.time_base))
        container.seek(pts, stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            if frame.pts == pts:
                return frame.to_ndarray(format="rgb24")
            if frame.pts > pts:
                break
        raise ValueError(f"{path}: could not decode frame {index} at PTS {pts}")

    def __getitem__(self, index):
        record = bisect_right(self.ends, index)
        step = index - (self.ends[record - 1] if record else 0)
        _, rows, video, positions, views = self.records[record]
        rgb = self.read_frame(video, step, len(rows))
        height, width, channels = rgb.shape
        if height % views or channels != 3:
            raise ValueError(f"{video}: unexpected camera stack shape {rgb.shape}")
        sample = action_sample(rows, step, self.chunk)
        stack = rgb.reshape(views, height // views, width, 3)
        for camera, position in zip(self.cameras, positions, strict=True):
            sample[image_key(camera)] = torch.from_numpy(stack[position]).permute(2, 0, 1)
        return sample


def action_sample(rows, step, chunk):
    future = step + np.arange(chunk)
    return {
        STATE: torch.from_numpy(rows[step, :DIM].copy()),
        ACTION: torch.from_numpy(rows[np.minimum(future, len(rows) - 1), DIM:]),
        PAD: torch.from_numpy(future >= len(rows)),
    }


class Normalize:
    def __init__(self, stats, config, device):
        self.stats = {key: val.to(device) for key, val in stats.items()}
        self.device = device
        self.cameras = config["cameras"]
        self.size = config["image_size"]
        self.mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)

    def __call__(self, raw):
        batch = {key: value.to(self.device, non_blocking=True) for key, value in raw.items()}
        for key, prefix in ((STATE, "state"), (ACTION, "action")):
            if key in batch:
                batch[key] = (batch[key] - self.stats[f"{prefix}_mean"]) / self.stats[f"{prefix}_std"]
        for camera in self.cameras:
            key = image_key(camera)
            image = batch[key].float().div_(255)
            height, width = image.shape[-2:]
            scale = self.size / max(height, width)
            target = (max(1, round(height * scale)), max(1, round(width * scale)))
            if (height, width) != target:
                image = interpolate(
                    image, target, mode="bilinear", align_corners=False, antialias=True,
                )
            extra_y, extra_x = self.size - target[0], self.size - target[1]
            if extra_y or extra_x:
                image = pad(
                    image, (extra_x // 2, extra_x - extra_x // 2,
                            extra_y // 2, extra_y - extra_y // 2),
                )
            batch[key] = (image - self.mean) / self.std
        return batch
