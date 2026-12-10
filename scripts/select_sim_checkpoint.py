"""Choose an ACT checkpoint on development seeds, then evaluate on fresh seeds."""

import argparse
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys


def score(checkpoint, output, seed, episodes, *, video, execute):
    command = [
        sys.executable, "-m", "act_looped", "sim", str(checkpoint),
        "--seed", str(seed), "--episodes", str(episodes), "--out", str(output),
        "--execute-actions", str(execute), "--bottles", "4",
    ]
    if not video:
        command.append("--no-video")
    subprocess.run(command, check=True)
    return json.loads((output / "summary.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute-actions", type=int, default=5)
    parser.add_argument("--dev-seed", type=int, default=100)
    parser.add_argument("--confirm-seed", type=int, default=200)
    args = parser.parse_args()
    dev_seeds = list(range(args.dev_seed, args.dev_seed + 3))
    confirm_seeds = list(range(args.confirm_seed, args.confirm_seed + 5))
    if set(dev_seeds) & set(confirm_seeds):
        parser.error("Development and confirmation seed ranges must be disjoint")

    reference = None
    candidates = []
    for i, checkpoint in enumerate(args.checkpoints):
        summary = score(checkpoint, args.out / "dev" / str(i), args.dev_seed, len(dev_seeds),
                        video=False, execute=args.execute_actions)
        settings = summary["training_config"], summary["training_signatures"]
        if reference is not None and settings != reference:
            parser.error("Candidates must come from the same training run settings and data")
        reference = settings
        counts = [world["bottles_in_bin"] for world in summary["worlds"]]
        candidates.append({
            "checkpoint": str(checkpoint), "step": summary["checkpoint_step"], "final_counts": counts,
            "min_final": min(counts), "mean_final": mean(counts),
        })
    chosen = max(candidates, key=lambda row: (row["min_final"], row["mean_final"], row["step"]))
    selection = {
        "rule": ["max_min_final", "max_mean_final", "latest_step"],
        "dev_seeds": dev_seeds, "confirm_seeds": confirm_seeds,
        "candidate_steps": sorted({row["step"] for row in candidates}),
    }
    (args.out / "selection.json").write_text(json.dumps({
        **selection, "chosen": chosen, "candidates": candidates,
    }, indent=2) + "\n")
    print(f"Selected {chosen['checkpoint']} using development counts {chosen['final_counts']}", flush=True)
    confirmation = score(
        Path(chosen["checkpoint"]), args.out / "confirm", args.confirm_seed, len(confirm_seeds),
        video=True, execute=args.execute_actions,
    )
    confirmation["selection"] = selection
    (args.out / "confirm" / "summary.json").write_text(json.dumps(confirmation, indent=2) + "\n")
    counts = [world["bottles_in_bin"] for world in confirmation["worlds"]]
    print(f"Final bottles on fresh seeds: {counts}", flush=True)


if __name__ == "__main__":
    main()
