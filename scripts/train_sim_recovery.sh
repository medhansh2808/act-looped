#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

root="$(realpath -m "${1:?Usage: bash scripts/train_sim_recovery.sh OUTPUT_ROOT [looped|act|deep] [depth]}")"
variant="${2:-looped}"
depth="${3:-4}"
data="$root/bottles-sim/pilot-500"
rendered="$root/bottles-sim/rendered-500"
run="$root/runs/$variant-sim-500-depth$depth"
python="$PWD/.venv/bin/python"
export PATH="$PWD/.venv/bin:$PATH"
export TORCH_HOME="$root/torch-cache"

bash scripts/fetch_abc.sh sim-pilot "$root/bottles-sim" 500
bash scripts/fetch_abc.sh sim

common=(--data "$data" --data-domain sim --variant "$variant" --depth "$depth" --image-size 224 --seed 0)
base_resume=()
if [[ -f "$run/base/last.pt" ]]; then
    base_resume=(--resume)
fi
"$python" -u -m act_looped train "${common[@]}" --out "$run/base" \
    --steps 40000 --lr 1e-4 --lr-drop-step 10000 --eval-every 1000 "${base_resume[@]}"

if [[ ! -f "$rendered/buffer.json" ]]; then
    "$python" -u -m act_looped.render_recovery --data "$data" --out "$rendered"
fi

tune_init=(--init-from "$run/base/last.pt")
if [[ -f "$run/tuned/last.pt" ]]; then
    tune_init=(--resume)
fi
"$python" -u -m act_looped train "${common[@]}" --out "$run/tuned" --rendered-data "$rendered" \
    --steps 3000 --lr 1e-5 --eval-every 500 --snapshot-every 1000 --batch-size 16 "${tune_init[@]}"

"$python" -u -m act_looped sim "$run/tuned/last.pt" --episodes 5 --seed 0 \
    --bottles 4 --execute-actions 5 --out "$run/sim"
PYTHONUNBUFFERED=1 "$python" - "$run/sim/summary.json" <<'PY'
import json
from pathlib import Path
import sys

worlds = json.loads(Path(sys.argv[1]).read_text())["worlds"]
counts = [world["bottles_in_bin"] for world in worlds]
print(f"Final bottles by seed: {counts}. At least three on every seed: {all(n >= 3 for n in counts)}.")
PY
