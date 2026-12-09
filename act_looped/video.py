"""Render offline action predictions over held-out ABC demonstration footage."""

from contextlib import nullcontext
import json
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import ACTION, DIM, PAD


FPS = 30
WIDTH = 1152
CAMERA_HEIGHT = 240
HEIGHT = 640
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIPPER = [6, 13]
RECORDED = (123, 216, 250)
PREDICTED = (190, 147, 255)
INK = (229, 235, 245)
MUTED = (154, 170, 190)


def label(image, text, x, y, color=INK, size=0.55):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


@torch.inference_mode()
def predict_episode(model, dataset, start, steps, execute, normalize, args, device):
    anchors = range(start, start + steps, execute)
    loader = DataLoader(
        Subset(dataset, anchors), batch_size=args.batch_size, num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    predicted = []
    actual = []
    model.eval()
    for raw in loader:
        batch = normalize(raw)
        targets = batch.pop(ACTION)
        valid = ~batch.pop(PAD)[:, :execute]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            chunk = model.predict_action_chunk(batch).float()
        predicted.append(chunk[:, :execute][valid].cpu().numpy())
        actual.append(targets[:, :execute][valid].cpu().numpy())
    return np.concatenate(predicted), np.concatenate(actual)


def draw_traces(recorded, predicted, episode, step):
    canvas = np.full((HEIGHT, WIDTH, 3), (18, 24, 36), dtype=np.uint8)
    label(canvas, f"ABC validation replay  |  {episode}", 20, 26, size=0.65)
    label(canvas, f"Checkpoint {step:,}   |   Recorded camera footage", 20, 49, color=MUTED)
    label(canvas, "Recorded command", 20, 332, RECORDED)
    label(canvas, "Predicted command", 212, 332, PREDICTED)
    label(canvas, "Shared scale within each joint or gripper", 418, 332, MUTED)
    panel_width = WIDTH // 2
    columns = []
    for arm, title in enumerate(("Left arm", "Right arm")):
        x = panel_width * arm
        label(canvas, title, x + 20, 354)
        start, end = x + 88, x + panel_width - 24
        columns.append((start, end))
        trace_x = np.rint(np.linspace(start, end, len(recorded))).astype(np.int32)
        for joint in range(7):
            y = 364 + joint * 37
            channel = arm * 7 + joint
            target, estimate = recorded[:, channel], predicted[:, channel]
            minimum = min(target.min(), estimate.min())
            span = max(target.max(), estimate.max()) - minimum
            label(canvas, "Grip" if joint == 6 else f"J{joint + 1}", x + 20, y + 21, MUTED)
            cv2.rectangle(canvas, (start, y), (end, y + 31), (36, 45, 62), -1)
            for values, color in ((target, RECORDED), (estimate, PREDICTED)):
                trace_y = y + 27 - np.rint(23 * (values - minimum) / max(float(span), 1e-6))
                points = np.column_stack((trace_x, trace_y)).astype(np.int32)
                if len(points) == 1:
                    cv2.circle(canvas, tuple(points[0]), 2, color, -1)
                else:
                    cv2.polylines(canvas, [points], False, color, 1, cv2.LINE_AA)
    return canvas, columns


def draw_cameras(canvas, rgb, positions, view_count, names):
    view_height, remainder = divmod(rgb.shape[0], view_count)
    if remainder:
        raise ValueError(f"Invalid camera stack shape {rgb.shape}")
    cell_width = WIDTH // len(names)
    for i, (position, name) in enumerate(zip(positions, names, strict=True)):
        image = rgb[position * view_height:(position + 1) * view_height]
        scale = min((cell_width - 20) / image.shape[1], CAMERA_HEIGHT / image.shape[0])
        width = max(1, round(image.shape[1] * scale))
        height = max(1, round(image.shape[0] * scale))
        x = i * cell_width + (cell_width - width) // 2
        y = 58 + (CAMERA_HEIGHT - height) // 2
        canvas[y:y + height, x:x + width] = cv2.resize(image, (width, height))
        label(canvas, {"top": "Top", "left": "Left wrist", "right": "Right wrist"}[name],
              i * cell_width + 16, 312, size=0.5)


def render(path, record, cameras, target, prediction, execute, step):
    episode, rows, video, positions, view_count = record
    canvas, columns = draw_traces(target, prediction, episode, step)
    temporary = path.with_suffix(".tmp.mp4")
    source = nullcontext(str(video)) if isinstance(video, Path) else video.open()
    try:
        with source as source_file, av.open(source_file) as original, av.open(str(temporary), "w") as output:
            stream = output.add_stream("libx264", rate=FPS, options={"preset": "fast", "crf": "21"})
            stream.width, stream.height = WIDTH, HEIGHT
            stream.pix_fmt = "yuv420p"
            count = 0
            for t, frame in enumerate(original.decode(video=0)):
                if t >= len(rows):
                    raise ValueError(f"{episode}: video has more frames than action data")
                image = canvas.copy()
                draw_cameras(image, frame.to_ndarray(format="rgb24"), positions, view_count, cameras)
                for start, end in columns:
                    x = start + round((end - start) * t / max(1, len(rows) - 1))
                    cv2.line(image, (x, 363), (x, 618), INK)
                label(image, f"{t / FPS:.2f}s   |   Chunk offset {t % execute + 1}/{execute}", 20, 631)
                for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                    output.mux(packet)
                count += 1
            if count != len(rows):
                raise ValueError(f"{episode}: decoded {count} frames for {len(rows)} action rows")
            for packet in stream.encode():
                output.mux(packet)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def render_validation(model, checkpoint, dataset, normalize, args, device):
    config = checkpoint["config"]
    execute = args.execute_actions or config["chunk"]
    if execute > config["chunk"]:
        raise ValueError(f"--execute-actions cannot exceed the trained chunk length {config['chunk']}")
    args.out.mkdir(parents=True, exist_ok=True)
    indices = np.linspace(0, len(dataset.records) - 1, min(args.episodes, len(dataset.records)), dtype=int)
    result = []
    physical_scale = checkpoint["stats"]["action_std"].numpy()
    for index in indices:
        record = dataset.records[index]
        episode, rows, *_ = record
        start = dataset.ends[index - 1] if index else 0
        predicted, recorded = predict_episode(model, dataset, start, len(rows), execute, normalize, args, device)
        if predicted.shape != (len(rows), DIM) or not np.isfinite(predicted).all():
            raise ValueError(f"{episode}: invalid predicted actions")
        error = np.abs(predicted - recorded)
        physical = error * physical_scale
        path = args.out / f"{episode}.mp4"
        render(path, record, config["cameras"], recorded, predicted, execute, checkpoint["step"])
        row = {
            "episode": episode, "video": path.name, "frames": len(rows),
            "normalized_mae": float(error.mean()), "arm_mae_rad": float(physical[:, ARM].mean()),
            "gripper_mae": float(physical[:, GRIPPER].mean()),
        }
        print(json.dumps(row), flush=True)
        result.append(row)
    summary = {
        "kind": "offline_demonstration_replay", "checkpoint": str(args.checkpoint),
        "step": checkpoint["step"], "variant": config["variant"],
        "chunk_size": config["chunk"], "replan_every": execute,
        "validation_signature": dataset.signature, "episodes": result,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
