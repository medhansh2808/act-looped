"""Compare looped and vanilla ACT on identical simulated bottle scenes."""

import argparse
import json
from math import comb
from pathlib import Path
from statistics import mean


def load(path, variant):
    summary = json.loads(path.read_text())
    if summary["kind"] != "closed_loop_abc_mujoco" or summary["variant"] != variant:
        raise ValueError(f"{path}: expected a closed-loop {variant} summary")
    worlds = {world["seed"]: world for world in summary["worlds"]}
    if not worlds or len(worlds) != summary["requested_episodes"] or len(worlds) != len(summary["worlds"]):
        raise ValueError(f"{path}: expected a complete run with unique seeds")
    return summary, worlds


def compare(looped_path, act_path):
    looped, looped_worlds = load(looped_path, "looped")
    act, act_worlds = load(act_path, "act")
    keys = ("task", "max_steps", "replan_every", "camera_resolution", "training_domain")
    for key in keys:
        if key not in looped or key not in act or looped[key] != act[key]:
            raise ValueError(f"Summaries must match on {key}")
    if looped.get("gripper_controller", {"hold_steps": 0}) != act.get("gripper_controller", {"hold_steps": 0}):
        raise ValueError("Summaries must use the same gripper controller settings")
    selection = looped.get("selection"), act.get("selection")
    if any(selection):
        if selection[0] != selection[1]:
            raise ValueError("Selected checkpoints must share the selection rule, seeds, and candidate steps")
        protocol = selection[0]
        if (
            set(protocol["confirm_seeds"]) != set(looped_worlds)
            or set(protocol["dev_seeds"]) & set(looped_worlds)
            or any(s["checkpoint_step"] not in protocol["candidate_steps"] for s in (looped, act))
        ):
            raise ValueError("Confirmation seeds or selected checkpoint steps do not match the protocol")
    elif looped["checkpoint_step"] != act["checkpoint_step"]:
        raise ValueError("Summaries must use the same checkpoint step")
    training_keys = ("training_config", "training_signatures")
    if any(not summary.get(key) for summary in (act, looped) for key in training_keys):
        raise ValueError("Summaries lack training provenance. Re-run both simulations with the updated evaluator.")
    ignored = {"variant", "depth"}
    if (
        {k: v for k, v in looped["training_config"].items() if k not in ignored}
        != {k: v for k, v in act["training_config"].items() if k not in ignored}
        or looped["training_signatures"] != act["training_signatures"]
    ):
        raise ValueError("Summaries must use matching training settings and episode snapshots")
    if looped_worlds.keys() != act_worlds.keys():
        raise ValueError("Summaries must use the same rollout seeds")

    paired = []
    for seed in sorted(looped_worlds):
        left, right = looped_worlds[seed], act_worlds[seed]
        if left["bottles"] != right["bottles"]:
            raise ValueError(f"Seed {seed} must use the same number of bottles")
        paired.append({"seed": seed, "bottles": left["bottles"],
                       "looped": left["bottles_in_bin"], "act": right["bottles_in_bin"]})
    differences = [row["looped"] - row["act"] for row in paired]
    wins = sum(delta > 0 for delta in differences)
    losses = sum(delta < 0 for delta in differences)
    non_ties = wins + losses
    p = sum(comb(non_ties, k) for k in range(wins, non_ties + 1)) / 2 ** non_ties
    return {
        "episodes": len(paired),
        "looped_at_least_three_every_seed": all(row["looped"] >= 3 for row in paired),
        "mean_final_bottles_looped": mean(row["looped"] for row in paired),
        "mean_final_bottles_act": mean(row["act"] for row in paired),
        "mean_paired_difference": mean(differences),
        "looped_wins": wins, "act_wins": losses, "ties": len(paired) - non_ties,
        "sign_test_one_sided_p": p, "per_seed": paired,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("looped", type=Path, help="Looped ACT summary.json")
    parser.add_argument("act", type=Path, help="Vanilla ACT summary.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        result = compare(args.looped, args.act)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    report = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
