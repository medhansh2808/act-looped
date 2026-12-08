#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mode="${1:-preview}"
case "$mode" in
    preview|full) ;;
    *) echo "Usage: bash scripts/fetch_abc.sh [preview|full]" >&2; exit 2 ;;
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
