"""Recover complete YAM episodes from an ABC release tar, including a partial download."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import TemporaryDirectory


TASK = "put_the_plastic_bottles_in_the_bin"
METADATA = "episode_metadata.json"
ROWS = "states_actions.bin"
VIDEO = "combined_camera-images-rgb.mp4"
FILES = {METADATA, ROWS, VIDEO}
ROW_SIZE = 28 * 8


def find_episodes(archive, end, task):
    members = defaultdict(dict)
    while archive.offset + tarfile.BLOCKSIZE <= end:
        try:
            member = archive.next()
        except tarfile.ReadError as error:
            if "unexpected end of data" in str(error):
                break
            raise
        if member is None or member.offset_data + member.size > end:
            break
        parts = PurePosixPath(member.name).parts
        if not member.isfile() or len(parts) != 3:
            continue
        split, episode, name = parts
        if split in ("train", "val") and episode != ".." and name in FILES:
            members[split, episode][name] = member

    splits = {"train": {}, "val": {}}
    for (split, episode), files in sorted(members.items()):
        if files.keys() != FILES or not all(member.size for member in files.values()):
            continue
        with archive.extractfile(files[METADATA]) as stream:
            metadata = json.load(stream)
        if metadata.get("task_name") != task:
            continue
        cameras = set(metadata["cameras"])
        has_top = "top" in cameras or {"top_left", "top_right"} <= cameras
        if not has_top or not {"left", "right"} <= cameras:
            continue
        rows, remainder = divmod(files[ROWS].size, ROW_SIZE)
        if remainder or rows != int(metadata.get("num_steps", rows)):
            continue
        splits[split][episode] = files
    return splits


def recover(archive, splits, output, manifest, index_only):
    if output.exists():
        raise ValueError(f"{output} already exists. Choose a new output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "recovered"
        staged.mkdir()
        if index_only:
            index = {
                "archive": os.path.relpath(Path(manifest["archive"]).resolve(), output.resolve()),
                "data_domain": manifest["data_domain"],
                "snapshot_bytes": manifest["snapshot_bytes"],
                "members": {
                    split: {
                        episode: {name: [member.offset_data, member.size] for name, member in files.items()}
                        for episode, files in episodes.items()
                    }
                    for split, episodes in splits.items()
                },
            }
            (staged / "archive_index.json").write_text(json.dumps(index) + "\n")
        else:
            for split, episodes in splits.items():
                for episode, files in episodes.items():
                    folder = staged / f"{split}_{manifest['data_domain']}" / episode
                    folder.mkdir(parents=True)
                    for name, member in files.items():
                        with archive.extractfile(member) as source, (folder / name).open("wb") as target:
                            shutil.copyfileobj(source, target, length=1024 * 1024)
        (staged / "recovery.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/bottles-recovered"))
    parser.add_argument("--task")
    parser.add_argument("--data-domain", choices=("real", "sim"), default="real")
    parser.add_argument("--dry-run", action="store_true", help="Count episodes without extracting")
    parser.add_argument("--index-only", action="store_true", help="Read episodes in place during training")
    args = parser.parse_args()
    task = args.task or ("sim_" + TASK if args.data_domain == "sim" else TASK)

    with args.archive.open("rb") as source:
        end = os.fstat(source.fileno()).st_size
        with tarfile.open(fileobj=source, mode="r:") as archive:
            splits = find_episodes(archive, end, task)
            train, val = splits["train"], splits["val"]
            if train.keys() & val.keys():
                parser.error("The recovered training and validation sets share episode IDs")
            validation = "official"
            if not val and len(train) >= 2:
                validation = "recovered_train_holdout"
                ranked = sorted(train, key=lambda name: hashlib.sha256(name.encode()).digest())
                count = max(1, len(train) // 10)
                for name in ranked[:count]:
                    val[name] = train.pop(name)

            manifest = {
                "archive": str(args.archive),
                "snapshot_bytes": end,
                "task": task,
                "data_domain": args.data_domain,
                "validation": validation if val else None,
                "episode_counts": {split: len(episodes) for split, episodes in splits.items()},
                "episode_ids": {split: sorted(episodes) for split, episodes in splits.items()},
            }
            print(json.dumps({key: value for key, value in manifest.items() if key != "episode_ids"}),
                  flush=True)
            if not train or not val:
                parser.error("Too few complete episodes for training and validation. Download more of the archive.")
            if not args.dry_run:
                recover(archive, splits, args.out, manifest, args.index_only)
                print(f"Recovered dataset at {args.out}", flush=True)


if __name__ == "__main__":
    main()
