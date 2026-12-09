"""Exercise ABC-format loading, ACT training, resume, and benchmarking on CPU."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import av
import numpy as np

TASK = "put_the_plastic_bottles_in_the_bin"


def make_episode(root, split, color):
    episode = root / f"{split}_real" / f"episode_{split}"
    episode.mkdir(parents=True)
    rows = np.arange(4 * 28, dtype="<f8").reshape(4, 28) / 100
    rows.tofile(episode / "states_actions.bin")
    (episode / "episode_metadata.json").write_text(
        json.dumps({"task_name": TASK, "num_steps": 4, "cameras": ["top", "left", "right"]})
    )
    with av.open(str(episode / "combined_camera-images-rgb.mp4"), "w") as video:
        stream = video.add_stream("libx264", rate=30)
        stream.width, stream.height = 64, 192
        stream.pix_fmt = "yuv420p"
        for i in range(len(rows)):
            pixels = np.full((stream.height, stream.width, 3), color + 10 * i, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            video.mux(stream.encode(frame))
        video.mux(stream.encode())


def run(root, *args):
    subprocess.run(
        [sys.executable, "-m", "act_looped", *args, "--data", str(root),
         "--device", "cpu", "--batch-size", "1", "--workers", "0"],
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
    )


def index_episodes(root):
    archive = root / "episodes.tar.part"
    with tarfile.open(archive, "w") as tar:
        for split in ("train", "val"):
            tar.add(root / f"{split}_real", arcname=split)
    index = root / "indexed"
    subprocess.run(
        [sys.executable, "scripts/recover_abc.py", str(archive), "--out", str(index), "--index-only"],
        check=True,
    )
    assert sorted(p.name for p in index.iterdir()) == ["archive_index.json", "recovery.json"]
    return index, archive


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_episode(root, "train", 20)
        make_episode(root, "val", 80)
        indexed, archive = index_episodes(root)
        common = ("--chunk", "3", "--image-size", "64", "--depth", "2",
                  "--eval-samples", "4", "--no-pretrained")
        checkpoints = []
        for variant in ("act", "deep", "looped"):
            output = root / variant
            launch = ("train", "--variant", variant, "--out", str(output), *common)
            if variant == "looped":
                run(indexed, *launch, "--steps", "1")
                archive.rename(archive.with_suffix(""))
                run(indexed, *launch, "--steps", "2", "--resume")
            else:
                run(root, *launch, "--steps", "2")
            checkpoints.append(str(output / "last.pt"))
        result = root / "result.json"
        run(root, "benchmark", *checkpoints, "--samples", "4", "--out", str(result))
        act, deep, looped = json.loads(result.read_text())
        assert act["decoder_parameters"] == looped["decoder_parameters"] < deep["decoder_parameters"]
        assert [item["decoder_depth"] for item in (act, deep, looped)] == [1, 2, 2]
        for item in (act, deep, looped):
            assert item["step"] == 2
            assert item["val_count_by_offset"] == [4, 3, 2]
            assert item["inference_ms_p50"] > 0
        videos = root / "videos"
        run(indexed, "video", checkpoints[-1], "--episodes", "1", "--out", str(videos))
        replay = json.loads((videos / "summary.json").read_text())
        assert replay["kind"] == "offline_demonstration_replay"
        assert replay["replan_every"] == 3
        episode = replay["episodes"][0]
        assert episode["frames"] == 4
        with av.open(str(videos / episode["video"])) as media:
            assert sum(1 for _ in media.decode(video=0)) == 4


if __name__ == "__main__":
    main()
