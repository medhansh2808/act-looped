# ACT-Looped

Can a weight-tied Transformer decoder predict bimanual action chunks as well as an untied decoder at the same effective depth? The first experiment uses the ABC YAM bottle-placement demonstrations and three variants of LeRobot ACT.

| Variant | Decoder weights | Decoder passes |
| --- | --- | --- |
| `act` | One standard ACT layer | 1 |
| `deep` | Four independent ACT layers | 4 |
| `looped` | One shared ACT layer | 4 |

The loop carries the action-query activations from pass to pass and cross-attends to the same observation memory each time. All three models use the same CVAE objective, ResNet-18 inputs, optimizer settings, action horizon, and seeded sample stream. The starting recipe uses three RGB views, 14 joint/gripper state values, and 20 future commands at 30 Hz.

## Set up a 4090

From the repository root on Linux, with Python 3.12, Git, FFmpeg, and an NVIDIA driver that supports the CUDA 12.8 PyTorch wheels:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
```

## Get ABC data

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Use the official ABC release downloader pinned to the ABC revision referenced by `vovw/abc-act`. The preview is a small download for a smoke run. The second command fetches the full **real** bottle-placement release into its own root.

```bash
mkdir -p vendor data
git clone https://github.com/amazon-far/abc.git vendor/abc
git -C vendor/abc checkout 6c467cebcecf16a4dce79e6fd87a7ca2281c3ef0

(cd vendor/abc && uv run --no-project --with tyro python prepare.py --cache ../../data/preview)

(cd vendor/abc && uv run --no-project --with tyro python -c 'from pathlib import Path; from prepare import FULL_TARS, fetch_tars; root = Path("../../data/bottles"); root.mkdir(parents=True, exist_ok=True); fetch_tars(root, [key for key in FULL_TARS if key.endswith("_real.tar")], skip_extract=False)')
```

Each data root contains `train_real/` and `val_real/` episode folders with metadata, aligned state/action rows, and stacked camera MP4s. Training filters to `put_the_plastic_bottles_in_the_bin` and computes normalization from the training split. Camera streams are decoded on demand by the data loader. For another ABC-130K task, accept the gated dataset terms, set `HF_TOKEN` in your environment, and use ABC's [official task exporter](https://github.com/amazon-far/abc/blob/main/abc_minimal/README.md#exporting-a-task-from-abc-130k). Pass the resulting cache root as `--data` and the metadata task name as `--task`.

## Smoke run

```bash
for variant in act deep looped; do
  python -m act_looped train --data data/preview --variant "$variant" \
    --out "runs/smoke-$variant" --steps 2 --eval-samples 8 --no-pretrained || break
done
```

## Train and compare

```bash
for variant in act deep looped; do
  python -m act_looped train --data data/bottles --variant "$variant" \
    --out "runs/$variant" --seed 0 --steps 10000 || break
done

python -m act_looped benchmark --data data/bottles --out runs/benchmark.json \
  runs/act/last.pt runs/deep/last.pt runs/looped/last.pt
```

The defaults use batch size 8, 160×160 images, four loader workers, CUDA BF16 and an ImageNet-initialized ResNet-18. If you change the batch size to fit your GPU, use the same value for each training run. The trainer saves logs in `metrics.jsonl`, saves `last.pt` after each validation, and selects `best.pt` by lowest validation MAE. Rerun a training command with `--resume` to restore optimizer and RNG state from `last.pt`. You can raise `--steps` to extend a run.

Use matched-update `last.pt` checkpoints for the primary comparison. Repeat the experiment with multiple paired seeds and report variation across them. For a loop-depth sweep, insert `--loop-depths 1 2 4 6 8` after the checkpoint paths. The trainer optimizes the configured depth, so each other evaluation depth is an ablation of the same trained checkpoint.

The benchmark reports masked validation MAE in normalized units, raw joint-angle and gripper errors, MAE by chunk offset, parameter counts, training throughput and peak allocated VRAM, and batch-one p50/p95 forward latency after warmup. Inference uses the ACT zero prior latent. The latency measurement starts with normalized tensors on the device and includes policy forward and GPU synchronization. This is an offline benchmark of recorded actions. Closed-loop simulator and real-robot success are outside this first experiment.

## References

- [Original ACT paper and implementation](https://github.com/tonyzhaozh/act)
- [LeRobot ACT baseline, v0.4.4](https://github.com/huggingface/lerobot/tree/v0.4.4/src/lerobot/policies/act)
- [ABC project and dataset](https://abc.bot/)
- [vovw/abc-act bottle-placement experiment](https://github.com/vovw/abc-act)
- [Recurrent-Depth VLA](https://arxiv.org/abs/2602.07845)
