"""Evaluate ACT checkpoints in the live ABC bottle-placement simulator."""

from contextlib import nullcontext
import csv
from fractions import Fraction
import json
import os
import sys

import av
import numpy as np
import torch

from .data import CAMERAS, DIM, STATE, Normalize, image_key
from .model import load_policy, parameter_counts
from .video import WIDTH, draw_cameras, label


TASK = "put_plastic_bottles_in_bin"
VIDEO_HEIGHT = 320
CAMERA_WIDTH, CAMERA_HEIGHT = 224, 168
GRIPPERS = (6, 13)


class GripperHold:
    """Keep one jaw closed across replans until it gets a sustained release command."""

    def __init__(self, min_steps, release_steps):
        self.min_steps = min_steps
        self.release_steps = release_steps
        self.held = None
        self.age = 0
        self.open_steps = 0

    def apply(self, command):
        if self.held is None:
            if command <= 0.2:
                self.held = command
                self.age = 1
                self.open_steps = 0
            return command

        self.open_steps = self.open_steps + 1 if command >= 0.8 else 0
        if self.age >= self.min_steps and self.open_steps >= self.release_steps:
            self.held = None
            return command

        self.age += 1
        self.held = min(self.held, command)
        return self.held


@torch.inference_mode()
def predict(model, observation, normalize, cameras, device):
    raw = {STATE: torch.from_numpy(observation["state"]).unsqueeze(0)}
    for name in cameras:
        raw[image_key(name)] = torch.from_numpy(observation["images"][name]).unsqueeze(0)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        actions = model.predict_action_chunk(normalize(raw))[0].float()
    actions = actions * normalize.stats["action_std"] + normalize.stats["action_mean"]
    if actions.ndim != 2 or actions.shape[1] != DIM or not torch.isfinite(actions).all().item():
        raise ValueError("Policy produced invalid simulator actions")
    actions[:, GRIPPERS] = actions[:, GRIPPERS].clamp(0, 1)
    return actions.cpu().numpy()


def record_frame(output, stream, obs, seed, step, score):
    frame = np.full((VIDEO_HEIGHT, WIDTH, 3), (18, 24, 36), dtype=np.uint8)
    images = [obs["images"][name].transpose(1, 2, 0) for name in CAMERAS]
    draw_cameras(frame, np.concatenate(images, axis=0), range(len(images)), len(images), CAMERAS)
    label(frame, f"ABC MuJoCo  |  Live ACT rollout  |  Seed {seed}", 20, 28, size=0.7)
    placed = score["num_bottles_in_bin"]
    total = score["num_active_bottles"]
    label(frame, f"Step {step}   |   Bottles in bin {placed}/{total}", 20, 50)
    for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
        output.mux(packet)


def write_trace(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    return path.name


def rollout(env, model, normalize, cameras, args, device, execute, seed):
    env.forget_arm_state()
    obs, _ = env.reset(seed=seed, randomize=True, options={
        "randomization": {"bottle_count": args.bottles},
    })
    initial = env.evaluate_task().to_info(squeeze=True)
    score = initial
    path = args.out / f"seed_{seed:03d}.mp4"
    temporary = path.with_suffix(".tmp.mp4")
    video_rate = Fraction(30, args.video_every)
    video = nullcontext() if args.no_video else av.open(str(temporary), "w")
    trace = []
    planned = []
    grippers = (
        [GripperHold(args.gripper_hold_steps, args.gripper_release_steps) for _ in GRIPPERS]
        if args.gripper_hold_steps else []
    )
    try:
        with video as output:
            if output is not None:
                stream = output.add_stream("libx264", rate=video_rate, options={"preset": "fast", "crf": "21"})
                stream.width, stream.height = WIDTH, VIDEO_HEIGHT
                stream.pix_fmt = "yuv420p"
                record_frame(output, stream, obs, seed, 0, initial)
            max_placed = initial["num_bottles_in_bin"]
            first_placement = 0 if max_placed else None
            for step in range(1, args.max_steps + 1):
                offset = (step - 1) % execute
                if offset == 0:
                    chunk = predict(model, obs, normalize, cameras, device)
                    if args.trace_gripper:
                        planned.extend((step, i, planned_action[6], planned_action[13])
                                       for i, planned_action in enumerate(chunk))
                record = output is not None and step % args.video_every == 0
                raw = chunk[offset]
                action = raw
                if grippers:
                    action = raw.copy()
                    for joint, controller in zip(GRIPPERS, grippers, strict=True):
                        action[joint] = controller.apply(raw[joint])
                obs, reward, terminated, truncated, info = env.step(
                    action, render_obs=record or step % execute == 0,
                )
                score = info["task_eval"]
                if args.trace_gripper:
                    state = env.get_state() if obs is None else obs["state"]
                    trace.append((step, action[6], state[6], action[13], state[13],
                                  score["num_bottles_in_bin"], raw[6], raw[13]))
                max_placed = max(max_placed, score["num_bottles_in_bin"])
                if first_placement is None and max_placed:
                    first_placement = step
                if output is not None and (record or terminated or truncated):
                    frame_obs = env.get_obs() if obs is None else obs
                    record_frame(output, stream, frame_obs, seed, step, score)
                if terminated or truncated:
                    break
            if output is not None:
                for packet in stream.encode():
                    output.mux(packet)
        if not args.no_video:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    trace_name = None
    plan_trace_name = None
    if args.trace_gripper:
        trace_name = write_trace(
            args.out / f"seed_{seed:03d}_grippers.csv",
            ("step", "left_command", "left_measured", "right_command", "right_measured",
             "bottles_in_bin", "left_predicted", "right_predicted"), trace,
        )
        plan_trace_name = write_trace(
            args.out / f"seed_{seed:03d}_gripper_plans.csv",
            ("replan_step", "offset", "left_predicted", "right_predicted", "executed"),
            ((t, offset, left, right, int(offset < execute and t + offset <= step))
             for t, offset, left, right in planned),
        )
    return {
        "seed": seed, "steps": step, "success": bool(score["success"]),
        "reward": reward, "bottles": int(score["num_active_bottles"]),
        "bottles_in_bin": int(score["num_bottles_in_bin"]),
        "max_bottles_in_bin": int(max_placed), "video": None if args.no_video else path.name,
        "first_bottle_step": first_placement,
        "gripper_trace": trace_name,
        "gripper_plan_trace": plan_trace_name,
    }


def evaluate_sim(args, device):
    if args.seed < 0:
        raise ValueError("--seed must be nonnegative")
    abc_root = args.abc_root.resolve()
    if not (abc_root / "abc_sim" / "__init__.py").is_file():
        raise ValueError(f"ABC simulator checkout not found at {abc_root}. Run bash scripts/fetch_abc.sh sim.")
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, str(abc_root))
    import abc_sim

    model, checkpoint = load_policy(args.checkpoint, device)
    config = checkpoint["config"]
    trained_depth = 1 if config["variant"] == "act" else config["depth"]
    depth = args.loop_depth or trained_depth
    if args.loop_depth is not None:
        if config["variant"] != "looped":
            raise ValueError("--loop-depth requires a looped checkpoint")
        model.model.decoder.depth = depth
    if config["task"] not in (
        "put_the_plastic_bottles_in_the_bin", "sim_put_the_plastic_bottles_in_the_bin",
    ):
        raise ValueError("The closed-loop evaluator supports bottle-placement checkpoints")
    execute = args.execute_actions or config["chunk"]
    if execute > config["chunk"]:
        raise ValueError(f"--execute-actions cannot exceed the trained chunk length {config['chunk']}")
    normalize = Normalize(checkpoint["stats"], config, device)
    args.out.mkdir(parents=True, exist_ok=True)
    worlds = []
    summary = {
        "kind": "closed_loop_abc_mujoco",
        "checkpoint": str(args.checkpoint), "checkpoint_step": checkpoint["step"],
        "training_domain": config.get("data_domain", "real"), "variant": config["variant"],
        "training_config": config, "training_signatures": checkpoint.get("signatures"),
        "trained_decoder_depth": trained_depth, "decoder_depth": depth, **parameter_counts(model),
        "task": TASK, "max_steps": args.max_steps, "replan_every": execute,
        "gripper_controller": {
            "hold_steps": args.gripper_hold_steps,
            **({"release_steps": args.gripper_release_steps} if args.gripper_hold_steps else {}),
        },
        "camera_resolution": [CAMERA_WIDTH, CAMERA_HEIGHT],
        "requested_episodes": args.episodes, "worlds": worlds,
    }
    env = abc_sim.make_env(
        task=TASK, render_cameras=True, camera_height=CAMERA_HEIGHT, camera_width=CAMERA_WIDTH,
        max_episode_steps=args.max_steps, terminate_on_success=True,
    )
    try:
        for seed in range(args.seed, args.seed + args.episodes):
            outcome = rollout(env, model, normalize, config["cameras"], args, device, execute, seed)
            worlds.append(outcome)
            summary["episodes_completed"] = len(worlds)
            summary["successes"] = sum(item["success"] for item in worlds)
            summary["success_rate"] = summary["successes"] / len(worlds)
            temp = args.out / "summary.tmp"
            temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            temp.replace(args.out / "summary.json")
            print(json.dumps(outcome), flush=True)
            print(f"Success {summary['successes']}/{len(worlds)}", flush=True)
    finally:
        env.close()
