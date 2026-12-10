"""Train and compare the three ACT decoder configurations."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .data import ACTION, CAMERAS, DIM, PAD, Episodes, Normalize
from .model import load_initial_weights, load_policy, parameter_counts, policy


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def precision(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def log(record, path=None):
    line = json.dumps(record, allow_nan=False)
    print(line, flush=True)
    if path is not None:
        with path.open("a") as handle:
            handle.write(line + "\n")


def save(payload, path):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def loader_options(args, device):
    return {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "generator": torch.Generator().manual_seed(0),
    }


def validation_loader(dataset, samples, args, device):
    indices = np.linspace(0, len(dataset) - 1, min(len(dataset), samples), dtype=int)
    return DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=args.batch_size,
        persistent_workers=args.workers > 0,
        **loader_options(args, device),
    )


@torch.inference_mode()
def evaluate(model, loader, normalize, device, chunk, timing=False):
    model.eval()
    counts = torch.zeros(chunk, device=device, dtype=torch.int64)
    sums = torch.zeros(3, chunk, device=device, dtype=torch.float64)
    first = None
    for raw in loader:
        batch = normalize(raw)
        action = batch.pop(ACTION)
        valid = ~batch.pop(PAD)
        with precision(device):
            prediction = model.predict_action_chunk(batch)
        error = (prediction.float() - action).abs().masked_fill(~valid.unsqueeze(-1), 0)
        physical = error * normalize.stats["action_std"]
        counts += valid.sum(dim=0)
        sums[0] += error.sum(dim=(0, 2), dtype=torch.float64) / DIM
        sums[1] += physical[..., [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].sum(
            dim=(0, 2), dtype=torch.float64
        ) / 12
        sums[2] += physical[..., [6, 13]].sum(dim=(0, 2), dtype=torch.float64) / 2
        if timing and first is None:
            first = {key: value[:1].contiguous() for key, value in batch.items()}
    support = counts.tolist()
    sums = sums.tolist()
    total = sum(support)
    result = {
        "val_samples": support[0],
        "val_normalized_mae": sum(sums[0]) / total,
        "val_arm_mae_rad": sum(sums[1]) / total,
        "val_gripper_mae": sum(sums[2]) / total,
        "val_mae_by_offset": [
            error / n if n else None for error, n in zip(sums[0], support, strict=True)
        ],
        "val_count_by_offset": support,
    }
    if timing:
        elapsed = []
        with precision(device):
            for _ in range(10):
                model.predict_action_chunk(first)
            sync(device)
            for _ in range(50):
                start = perf_counter()
                model.predict_action_chunk(first)
                sync(device)
                elapsed.append((perf_counter() - start) * 1000)
        result.update(
            inference_ms_p50=float(np.percentile(elapsed, 50)),
            inference_ms_p95=float(np.percentile(elapsed, 95)),
        )
    return result


def fit(args, device):
    if args.variant != "act" and args.depth < 2:
        raise ValueError("The deep and looped models require --depth >= 2")
    if len(args.cameras) != len(set(args.cameras)):
        raise ValueError("Camera names must be unique")
    config = {
        key: getattr(args, key)
        for key in ("variant", "task", "depth", "cameras", "chunk", "image_size", "seed",
                    "batch_size", "pretrained", "lr", "eval_every", "eval_samples")
    }
    if args.data_domain == "sim":
        config["data_domain"] = args.data_domain
    if args.lr_drop_step:
        config["lr_drop_step"] = args.lr_drop_step
    if args.camera_ids:
        config["camera_ids"] = True
    source = Episodes(args.data, "train", config)
    train = source
    if args.rendered_data:
        from .rendered import RenderedEpisodes

        train = RenderedEpisodes(args.rendered_data, source)
    val = Episodes(args.data, "val", config)
    if train.ids & val.ids:
        raise ValueError("Train and validation splits share episode IDs")
    signatures = {"train": train.signature, "val": val.signature}
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    last = output / "last.pt"
    if not args.resume and any(output.iterdir()):
        raise ValueError(f"{output} already contains files. Use --resume or choose a new path.")
    checkpoint = torch.load(last, weights_only=True, map_location="cpu") if args.resume else None
    init = torch.load(args.init_from, weights_only=True, map_location="cpu") if args.init_from else None
    if init:
        keys = ("variant", "depth", "task", "data_domain", "cameras", "chunk", "image_size", "pretrained")
        if any(init["config"].get(key) != config.get(key) for key in keys):
            raise ValueError("Fine-tuning settings must match the checkpoint architecture, task, and data domain")
        if init["config"].get("camera_ids") and not config.get("camera_ids"):
            raise ValueError("Use --camera-ids to initialize from a camera-ID checkpoint")
        if init["signatures"] != {"train": source.signature, "val": val.signature}:
            raise ValueError("Fine-tuning needs a checkpoint trained on the original data split")
    if checkpoint and (checkpoint["config"] != config or checkpoint["signatures"] != signatures):
        raise ValueError("Resume needs the same config and ABC episode snapshots")
    cursor = checkpoint["step"] if checkpoint else 0
    if cursor >= args.steps:
        print(f"Already completed {cursor} updates", flush=True)
        return
    initialized = checkpoint or init
    stats = initialized["stats"] if initialized else source.statistics()
    seconds = checkpoint["train_seconds"] if checkpoint else 0.0
    peak = checkpoint["peak_train_bytes"] if checkpoint else 0
    best = checkpoint["best"] if checkpoint else math.inf

    torch.manual_seed(args.seed)
    model = policy(config, device, initialize_backbone=initialized is None)
    if init:
        load_initial_weights(model, init, config)
    del initialized, init
    optimizer = torch.optim.AdamW(model.get_optim_params(), weight_decay=1e-4, lr=args.lr)
    for group in optimizer.param_groups:
        group["lr"] = args.lr
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng_cpu"])
        if device.type == "cuda" and checkpoint["rng_cuda"] is not None:
            torch.cuda.set_rng_state(checkpoint["rng_cuda"], device)
        del checkpoint
    normalizer = Normalize(stats, config, device)
    validation = validation_loader(val, args.eval_samples, args, device)
    indices = torch.randint(
        len(train), (args.steps, args.batch_size), generator=torch.Generator().manual_seed(args.seed)
    )
    loader = DataLoader(
        train, batch_sampler=indices[cursor:].tolist(), **loader_options(args, device)
    )
    info = {
        "config": config, "signatures": signatures, "train_episodes": len(train.ids),
        "val_episodes": len(val.ids), "train_frames": len(train), "val_frames": len(val),
        **parameter_counts(model),
    }
    (output / "config.json").write_text(json.dumps(info, indent=2) + "\n")
    log(info)
    metrics_path = output / "metrics.jsonl"
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    started = perf_counter()
    for step, raw in enumerate(loader, cursor + 1):
        if args.lr_drop_step and step == max(cursor + 1, args.lr_drop_step + 1):
            for group in optimizer.param_groups:
                group["lr"] = args.lr * 0.3
        optimizer.zero_grad(set_to_none=True)
        with precision(device):
            loss, parts = model(normalizer(raw))
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % args.log_every == 0:
            log({"step": step, "loss": loss.item(), "grad_norm": grad.item(), **parts}, metrics_path)
        if step % args.eval_every and step != args.steps:
            continue

        sync(device)
        seconds += perf_counter() - started
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        metrics = evaluate(model, validation, normalizer, device, args.chunk)
        log(
            {"step": step, "train_seconds": seconds, "peak_train_bytes": peak, **metrics},
            metrics_path,
        )
        improved = metrics["val_normalized_mae"] < best
        best = min(best, metrics["val_normalized_mae"])
        payload = {
            "config": config, "signatures": signatures, "step": step, "best": best,
            "stats": stats, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "train_seconds": seconds, "peak_train_bytes": peak,
            "training_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        }
        if improved:
            save(payload, output / "best.pt")
        save(payload, last)
        if args.snapshot_every and step % args.snapshot_every == 0:
            snapshot = {key: value for key, value in payload.items()
                        if key not in ("optimizer", "rng_cpu", "rng_cuda")}
            save(snapshot, output / f"step-{step:06d}.pt")
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()


def validation_dataset(root, checkpoint):
    dataset = Episodes(root, "val", checkpoint["config"])
    if dataset.signature != checkpoint["signatures"]["val"]:
        raise ValueError(f"{root}: validation episode snapshot differs from training")
    return dataset


def benchmark(args, device):
    rows = []
    reference = None
    for path in args.checkpoints:
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        config = checkpoint["config"]
        matched = {key: value for key, value in config.items() if key != "variant"}
        matched["signatures"] = checkpoint["signatures"]
        if reference is not None and matched != reference:
            raise ValueError(f"{path}: checkpoint settings or data do not match")
        reference = matched
        val = validation_dataset(args.data, checkpoint)
        loader = validation_loader(val, args.samples, args, device)
        normalizer = Normalize(checkpoint["stats"], config, device)
        model = policy(config, device)
        model.load_state_dict(checkpoint["model"])
        variant = config["variant"]
        trained_depth = 1 if variant == "act" else config["depth"]
        depths = (args.loop_depths or [trained_depth]) if variant == "looped" else [trained_depth]
        for depth in depths:
            if variant == "looped":
                model.model.decoder.depth = depth
            row = {
                "checkpoint": str(path), "step": checkpoint["step"], "variant": variant,
                "seed": config["seed"], "decoder_depth": depth, "trained_depth": trained_depth,
                "peak_train_bytes": checkpoint["peak_train_bytes"],
                "training_device": checkpoint["training_device"],
                "inference_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "train_samples_per_second": (
                    checkpoint["step"] * config["batch_size"] / checkpoint["train_seconds"]
                ),
                **parameter_counts(model),
                **evaluate(model, loader, normalizer, device, config["chunk"], timing=True),
            }
            log(row)
            rows.append(row)
        del checkpoint, model, loader
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


def video(args, device):
    from .video import render_validation

    model, checkpoint = load_policy(args.checkpoint, device)
    config = checkpoint["config"]
    val = validation_dataset(args.data, checkpoint)
    normalizer = Normalize(checkpoint["stats"], config, device)
    render_validation(model, checkpoint, val, normalizer, args, device)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    bench = commands.add_parser("benchmark")
    videos = commands.add_parser("video", help="Render offline predictions on validation episodes")
    sim = commands.add_parser("sim", help="Run closed-loop policy rollouts in ABC MuJoCo")
    for command in (train, bench, videos):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        command.add_argument("--workers", type=int, default=4)
        command.add_argument("--batch-size", type=positive, default=8)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--variant", choices=("act", "deep", "looped"), required=True)
    train.add_argument("--task")
    train.add_argument("--data-domain", choices=("real", "sim"), default="real")
    train.add_argument("--depth", type=positive, default=4)
    train.add_argument("--chunk", type=positive, default=20)
    train.add_argument("--cameras", nargs="+", choices=CAMERAS, default=list(CAMERAS))
    train.add_argument("--camera-ids", action="store_true", help="Learn a distinct visual embedding for each camera")
    train.add_argument("--image-size", type=positive, default=160)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--steps", type=positive, default=10000)
    train.add_argument("--lr", type=float, default=1e-5)
    train.add_argument("--lr-drop-step", type=positive, help="Reduce the learning rate to 30%% after this update")
    train.add_argument("--log-every", type=positive, default=25)
    train.add_argument("--eval-every", type=positive, default=500)
    train.add_argument("--snapshot-every", type=positive, help="Keep a model-only checkpoint at this interval")
    train.add_argument("--eval-samples", type=positive, default=512)
    train.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--init-from", type=Path)
    train.add_argument("--rendered-data", type=Path)
    bench.add_argument("checkpoints", nargs="+", type=Path)
    bench.add_argument("--samples", type=positive, default=2048)
    bench.add_argument("--loop-depths", type=positive, nargs="+")
    bench.add_argument("--out", type=Path)
    videos.add_argument("checkpoint", type=Path)
    videos.add_argument("--episodes", type=positive, default=3)
    videos.add_argument("--execute-actions", type=positive)
    videos.add_argument("--out", type=Path, required=True)
    videos.set_defaults(workers=0)
    sim.add_argument("checkpoint", type=Path)
    sim.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    sim.add_argument("--abc-root", type=Path, default=Path(__file__).resolve().parents[1] / "vendor/abc")
    sim.add_argument("--out", type=Path, required=True)
    sim.add_argument("--episodes", type=positive, default=5)
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--max-steps", type=positive, default=2100)
    sim.add_argument("--execute-actions", type=positive)
    sim.add_argument("--loop-depth", type=positive, help="Override the number of passes for a looped checkpoint")
    sim.add_argument("--bottles", type=int, choices=range(2, 7), default=4)
    sim.add_argument("--video-every", type=positive, default=2)
    sim.add_argument("--no-video", action="store_true")
    sim.add_argument("--trace-gripper", action="store_true", help="Save commanded and measured gripper opening per step")
    sim.add_argument("--gripper-hold-steps", type=positive, default=0,
                     help="Optional minimum closed duration after a near-close action")
    sim.add_argument("--gripper-release-steps", type=positive, default=5,
                     help="Consecutive near-open actions required for release when holding")
    sim.set_defaults(workers=0)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.command == "train" and (args.lr <= 0 or not math.isfinite(args.lr)):
        parser.error("--lr must be positive and finite")
    if args.command == "train":
        if args.resume and args.init_from:
            parser.error("--resume and --init-from are mutually exclusive")
        if args.rendered_data and not (args.init_from or args.resume):
            parser.error("--rendered-data requires --init-from or --resume")
        if args.snapshot_every and args.snapshot_every % args.eval_every:
            parser.error("--snapshot-every must be a multiple of --eval-every")
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("CUDA with bfloat16 support is required. Check the driver and PyTorch wheels.")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    if args.command == "train":
        if args.task is None:
            prefix = "sim_" if args.data_domain == "sim" else ""
            args.task = prefix + "put_the_plastic_bottles_in_the_bin"
        fit(args, device)
    elif args.command == "benchmark":
        benchmark(args, device)
    elif args.command == "video":
        video(args, device)
    else:
        from .sim import evaluate_sim

        evaluate_sim(args, device)


if __name__ == "__main__":
    main()
