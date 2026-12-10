"""Generate closed-loop fine-tuning inputs around successful ABC-Sim states."""

import argparse
from collections import defaultdict
import io
import json
import os
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

from .archive import read_archive_index
from .data import CAMERAS, DIM, Episodes
from .sim import CAMERA_HEIGHT, CAMERA_WIDTH, TASK


SCENE = "scene_assembled.xml"
POSES = "scene_qpos.npy"


def find_sidecars(archive, limit, ids):
    found = defaultdict(dict)
    while archive.offset + tarfile.BLOCKSIZE <= limit:
        try:
            member = archive.next()
        except tarfile.ReadError as error:
            if "unexpected end of data" in str(error):
                break
            raise
        if member is None or member.offset_data + member.size > limit:
            break
        parts = member.name.split("/")
        if member.isfile() and len(parts) == 3 and parts[1] in ids and parts[2] in (SCENE, POSES):
            found[parts[1]][parts[2]] = member
    return found


def anchors(rows, count, rng):
    count = min(len(rows), count)
    rest = np.arange(len(rows))
    uniform = np.linspace(0, len(rows) - 1, (count + 1) // 2, dtype=int)
    remaining = np.setdiff1d(rest, uniform)
    grippers = rows[:, [DIM + 6, DIM + 13]]
    before = np.maximum(0, remaining - 4)
    after = np.minimum(len(rows) - 1, remaining + 4)
    motion = np.abs(grippers[after] - grippers[before]).sum(axis=1)
    # Keep both gripper-transition and ordinary observations in the buffer.
    scores = motion + rng.random(len(remaining)) * 1e-4
    transitions = remaining[np.argsort(-scores)[:count - len(uniform)]]
    return np.sort(np.concatenate((uniform, transitions)))


def render_scene(env, poses, steps, cameras, folder, rng):
    import mujoco

    folder.mkdir()
    frames = np.lib.format.open_memmap(
        folder / "images.npy", mode="w+", dtype=np.uint8,
        shape=(len(steps), len(cameras), 3, CAMERA_HEIGHT, CAMERA_WIDTH),
    )
    states = np.empty((len(steps), DIM), dtype=np.float32)
    for i, step in enumerate(steps):
        env.data.qpos[:] = poses[step]
        env.data.qvel[:] = 0
        if rng.random() < 0.5:
            state = env.get_state()
            state += rng.normal(0, 0.01, size=DIM).astype(np.float32)
            state[[6, 13]] = state[[6, 13]].clip(0, 1)
            env._set_qpos_from_state(state)
        mujoco.mj_forward(env.model, env.data)
        observation = env.get_obs()
        states[i] = observation["state"]
        for j, camera in enumerate(cameras):
            frames[i, j] = observation["images"][camera]
    frames.flush()
    np.savez(folder / "samples.npz", steps=steps, states=states)


def generate(args):
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, str(args.abc_root.resolve()))
    import abc_sim
    from abc_minimal.episode_io import localize_scene_assets

    config = {
        "data_domain": "sim", "task": "sim_put_the_plastic_bottles_in_the_bin",
        "chunk": 20, "cameras": list(CAMERAS),
    }
    source = Episodes(args.data, "train", config)
    index, path = read_archive_index(args.data / "archive_index.json", "sim")
    rows_by_id = {name: rows for name, rows, *_ in source.records}
    assets = Path(abc_sim.__file__).parent / "models/assets"
    rng = np.random.default_rng(args.seed)
    chosen = []
    if args.out.exists():
        raise ValueError(f"Output directory already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, mode="r:") as archive, TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "buffer"
        stage.mkdir()
        sidecars = find_sidecars(archive, index["snapshot_bytes"], source.ids)
        for name in rng.permutation(sorted(sidecars)):
            files = sidecars[name]
            if files.keys() != {SCENE, POSES}:
                continue
            with archive.extractfile(files[SCENE]) as file:
                xml, _ = localize_scene_assets(file.read().decode(), assets)
            with archive.extractfile(files[POSES]) as file:
                poses = np.load(io.BytesIO(file.read()), allow_pickle=False)
            env = abc_sim.make_env(
                task=TASK, render_cameras=True, camera_width=CAMERA_WIDTH, camera_height=CAMERA_HEIGHT,
                scene_xml_string=xml, enable_task_randomizer=False,
            )
            try:
                rows = rows_by_id[name]
                if poses.shape != (len(rows), env.model.nq):
                    raise ValueError(f"{name}: saved scene poses do not match the episode")
                if not env._task_evaluator.evaluate_qpos_batch(poses).success.any():
                    continue
                env.reset(seed=args.seed, randomize=False)
                steps = anchors(rows, args.samples_per_episode, rng)
                render_scene(env, poses, steps, source.cameras, stage / name, rng)
            finally:
                env.close()
            chosen.append(str(name))
            print(f"Rendered {len(chosen)}/{args.episodes}: {name} ({len(steps)} frames)", flush=True)
            if len(chosen) == args.episodes:
                break
        if not chosen:
            raise ValueError("No successful training demonstrations with saved simulator poses")
        manifest = {"source_signature": source.signature, "episodes": chosen,
                    "cameras": source.cameras, "seed": args.seed}
        (stage / "buffer.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(args.out)
    print(f"Rendered buffer ready at {args.out} ({len(chosen)} episodes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--abc-root", type=Path, default=Path(__file__).resolve().parents[1] / "vendor/abc")
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--samples-per-episode", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.episodes < 1 or args.samples_per_episode < 1:
        parser.error("Episode and sample counts must be positive")
    generate(args)


if __name__ == "__main__":
    main()
