#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mode="${1:-preview}"
project_root="$PWD"
case "$mode" in
    preview|full|sim) ;;
    sim-data) sim_cache="$(realpath -m "${2:-data/bottles-sim}")" ;;
    sim-index) sim_cache="$(realpath -m "${2:-data/bottles-sim-indexed}")" ;;
    *) echo "Usage: bash scripts/fetch_abc.sh [preview|full|sim|sim-data [cache-dir]|sim-index [cache-dir]]" >&2; exit 2 ;;
esac

revision=6c467cebcecf16a4dce79e6fd87a7ca2281c3ef0
if [[ ! -d vendor/abc/.git ]]; then
    mkdir -p vendor
    git clone https://github.com/amazon-far/abc.git vendor/abc
fi
git -C vendor/abc checkout --detach "$revision"
cd vendor/abc

if [[ "$mode" == preview ]]; then
    uv run --no-project --python 3.12 --with tyro python prepare.py --cache ../../data/preview
elif [[ "$mode" == sim ]]; then
    uv run --no-project --python 3.12 --with tyro python prepare.py --sim-task put_plastic_bottles_in_bin
elif [[ "$mode" == sim-data ]]; then
    uv run --no-project --python 3.12 --with tyro python prepare.py \
        --sim-data sim_put_the_plastic_bottles_in_the_bin --cache "$sim_cache"
elif [[ "$mode" == sim-index ]]; then
    if [[ -f "$sim_cache/index/archive_index.json" && -f "$sim_cache/bottles-sim.tar" ]]; then
        printf 'ABC simulation dataset ready at %s\n' "$sim_cache/index"
        exit 0
    fi
    uv run --no-project --python 3.12 --with tyro python - "$sim_cache" <<'PY'
from pathlib import Path
import sys

from prepare import download_url, verify_sha256

root = Path(sys.argv[1])
# Pinned to the bottle-placement v3 entry in ABC's sim_224 manifest.
url = "https://abc-data.timehorizons.org/dataset/sim_224/sim_put_the_plastic_bottles_in_the_bin_v3.tar"
size = 14_125_608_960
sha256 = "af7701e910c0f1fcb796b0aef06e19aada1813b85c4a4be20934138471fe5d5a"
archive = root / "bottles-sim.tar"
download_url(url, archive, expected=size)
verify_sha256(archive, sha256, archive.name)
PY
    if [[ ! -f "$sim_cache/index/archive_index.json" ]]; then
        python3 "$project_root/scripts/recover_abc.py" "$sim_cache/bottles-sim.tar" \
            --data-domain sim --index-only --out "$sim_cache/index"
    fi
else
    uv run --no-project --python 3.12 --with tyro python - <<'PY'
from pathlib import Path

from prepare import FULL_TARS, fetch_tars

root = Path("../../data/bottles")
root.mkdir(parents=True, exist_ok=True)
real = [key for key in FULL_TARS if key.endswith("_real.tar")]
if len(real) != 1:
    raise RuntimeError(f"Expected one real bottle-placement archive, got {real}")
fetch_tars(root, real, skip_extract=False)
PY
fi
