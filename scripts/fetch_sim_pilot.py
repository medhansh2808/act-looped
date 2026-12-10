"""Download just enough of the ABC-Sim bottle archive for a pilot."""

import hashlib
from http.client import IncompleteRead
from pathlib import Path
import sys
import tarfile
from urllib.error import URLError
from urllib.request import Request, urlopen

from recover_abc import TASK, find_episodes, recover


BLOCK_BYTES = 8 * 1024 * 1024
SIM_TASK = "sim_" + TASK


def complete_train_episodes(path):
    size = path.stat().st_size if path.is_file() else 0
    if size < tarfile.BLOCKSIZE:
        return {}
    with tarfile.open(path, mode="r:") as archive:
        return find_episodes(archive, size, SIM_TASK)["train"]


def download_until_ready(path, url, total_size, existing, count):
    episodes = existing
    for attempt in range(1, 6):
        offset = path.stat().st_size if path.is_file() else 0
        headers = {"User-Agent": "abc-prepare/1.0", "Range": f"bytes={offset}-"}
        request = Request(f"{url}?act_looped_offset={offset}", headers=headers)
        try:
            with urlopen(request, timeout=60) as response, path.open("ab") as target:
                content_range = response.headers.get("Content-Range", "")
                full_response = offset == 0 and response.status == 200
                valid_range = (
                    response.status == 206 and content_range.startswith(f"bytes {offset}-")
                    and content_range.endswith(f"/{total_size}")
                )
                if not (full_response or valid_range):
                    raise ValueError(f"Unexpected archive response at byte {offset}: {response.status} {content_range}")
                while offset < total_size:
                    block = response.read(min(BLOCK_BYTES, total_size - offset))
                    if not block:
                        raise EOFError("Archive response ended early")
                    target.write(block)
                    target.flush()
                    offset += len(block)
                    episodes = complete_train_episodes(path)
                    print(f"{len(episodes)}/{count} complete demos, {offset / 1e6:.1f} MB stored", flush=True)
                    if len(episodes) >= count:
                        return episodes
        except (URLError, IncompleteRead, ConnectionError, TimeoutError, EOFError) as error:
            if attempt == 5:
                raise
            print(f"Retry {attempt}/5 from byte {path.stat().st_size if path.exists() else 0}: {error}",
                  flush=True)
            continue
        break
    raise ValueError(f"Only {len(episodes)} complete training episodes found in {path}")


def main(root, url, total_size, count):
    if not 10 <= count <= 5588:
        raise ValueError("Pilot demo count must be between 10 and 5588")
    output = root / f"pilot-{count}"
    if (output / "archive_index.json").is_file():
        print(f"ABC-Sim pilot ready at {output}")
        return
    if output.exists():
        raise ValueError(f"Pilot output directory already exists: {output}")
    root.mkdir(parents=True, exist_ok=True)
    archive_path = root / "bottles-sim.tar"
    if not archive_path.is_file():
        archive_path = archive_path.with_suffix(".tar.part")
    episodes = complete_train_episodes(archive_path)
    if len(episodes) < count:
        if archive_path.suffix != ".part":
            raise ValueError(f"Only {len(episodes)} complete training episodes found in {archive_path}")
        episodes = download_until_ready(archive_path, url, total_size, episodes, count)

    first = sorted(episodes, key=lambda name: min(m.offset for m in episodes[name].values()))[:count]
    held_out = set()
    for start in range(0, count, 100):
        block = first[start:start + 100]
        ranked = sorted(block, key=lambda name: hashlib.sha256(name.encode()).digest())
        held_out.update(ranked[:len(block) // 10])
    splits = {
        "train": {name: episodes[name] for name in first if name not in held_out},
        "val": {name: episodes[name] for name in first if name in held_out},
    }
    manifest = {
        "archive": str(archive_path), "snapshot_bytes": archive_path.stat().st_size,
        "task": SIM_TASK, "data_domain": "sim", "validation": "pilot_train_holdout",
        "episode_counts": {split: len(group) for split, group in splits.items()},
        "episode_ids": {split: sorted(group) for split, group in splits.items()},
    }
    with tarfile.open(archive_path, mode="r:") as archive:
        recover(archive, splits, output, manifest, index_only=True)
    print(f"ABC-Sim pilot ready at {output} ({len(splits['train'])} train, {len(splits['val'])} validation)",
          flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
