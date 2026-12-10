"""Policy observations rendered near saved simulator states for fine-tuning."""

from bisect import bisect_right
import hashlib
from itertools import accumulate
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import STATE, action_sample, image_key


class RenderedEpisodes(Dataset):
    def __init__(self, root, source):
        description = (root / "buffer.json").read_bytes()
        manifest = json.loads(description)
        if manifest["source_signature"] != source.signature or manifest["cameras"] != list(source.cameras):
            raise ValueError("The rendered buffer was built from a different training split or camera order")
        by_id = {name: rows for name, rows, *_ in source.records}
        self.records = []
        self.ids = set(manifest["episodes"])
        self.chunk = source.chunk
        self.cameras = source.cameras
        digest = hashlib.sha256(description)
        for name in sorted(self.ids):
            folder = root / name
            sample_bytes = (folder / "samples.npz").read_bytes()
            digest.update(hashlib.sha256(sample_bytes).digest())
            with np.load(folder / "samples.npz") as samples:
                steps, states = samples["steps"], samples["states"]
            frames = np.load(folder / "images.npy", mmap_mode="r")
            if len(steps) != len(states) or len(steps) != len(frames) or not len(steps):
                raise ValueError(f"{folder}: invalid rendered sample count")
            self.records.append((by_id[name], steps, states, frames))
        if not self.records:
            raise ValueError(f"No rendered samples in {root}")
        self.signature = digest.hexdigest()
        self.ends = list(accumulate(len(steps) for _, steps, _, _ in self.records))

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        episode = bisect_right(self.ends, index)
        i = index - (self.ends[episode - 1] if episode else 0)
        rows, steps, states, frames = self.records[episode]
        sample = action_sample(rows, steps[i], self.chunk)
        sample[STATE] = torch.from_numpy(states[i].copy())
        for j, camera in enumerate(self.cameras):
            sample[image_key(camera)] = torch.from_numpy(frames[i, j].copy())
        return sample
