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

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). Use the official ABC release downloader pinned to the ABC revision referenced by `vovw/abc-act`. Use the preview for a smoke run or fetch the full real-robot archive for the benchmark.

```bash
bash scripts/fetch_abc.sh preview
bash scripts/fetch_abc.sh full
```

Each data root contains `train_real/` and `val_real/` episode folders with metadata, aligned state/action rows, and stacked camera MP4s. Training filters to `put_the_plastic_bottles_in_the_bin` and computes normalization from the training split. Camera streams are decoded on demand by the data loader. For another ABC-130K task, accept the gated dataset terms, set `HF_TOKEN` in your environment, and use ABC's [official task exporter](https://github.com/amazon-far/abc/blob/main/abc_minimal/README.md#exporting-a-task-from-abc-130k). Pass the resulting cache root as `--data` and the metadata task name as `--task`.

### Recover a partial download

If you already started downloading the real-robot archive, index just the complete bottle-placement episodes that are present. This writes a small index and reads the episode data directly from the archive during training.

```bash
python scripts/recover_abc.py data/bottles/bottles_in_bin_real.tar.part --index-only
```

If the download finished, pass the `.tar` path. Keep the archive at its original location and use `--data data/bottles-recovered` for all training and benchmark commands below. If the recovered prefix contains no official validation episodes, the script holds out about 10% of the recovered training episodes by episode ID, with a minimum of one. Save `recovery.json` with benchmark results to record the episode IDs and validation source.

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

The benchmark reports masked validation MAE in normalized units, raw joint-angle and gripper errors, MAE by chunk offset, parameter counts, training throughput and peak allocated VRAM, and batch-one p50/p95 forward latency after warmup. Inference uses the ACT zero prior latent. The latency measurement starts with normalized tensors on the device and includes policy forward and GPU synchronization. These metrics measure action error on demonstration observations.

### Closed-loop simulation

```bash
python -m pip install 'mujoco~=3.8.0'
bash scripts/fetch_abc.sh sim
python -m act_looped sim runs/looped/last.pt \
  --out runs/looped/sim --episodes 5
```

The simulator command downloads about 46 MB of scene assets. The policy observes the three live simulated cameras and joint state. The camera views use the ABC simulation recordings' 224×168 resolution and pass through the same aspect-preserving resize and padding as the training images. MuJoCo applies the predicted joint and gripper commands, then produces the next observation. By default each seed starts a fresh randomized four-bottle scene, replans every trained chunk, and stops when ABC's evaluator reports that all bottles are in the bin or the 2,100-action limit is reached. Each run writes `summary.json` and one MP4 per seed. Reuse the same seeds, action budget, and replanning interval for model comparisons.

The real ABC checkpoint can run in sim as a real-to-sim transfer test. To train a separate policy on ABC's simulated bottle-placement demonstrations, use:

```bash
bash scripts/fetch_abc.sh sim-index
python -m act_looped train --data data/bottles-sim-indexed/index --data-domain sim \
  --variant looped --out runs/looped-sim-data
```

`sim-index` downloads and verifies the task archive, then indexes it in place. The [upstream manifest](https://abc-data.timehorizons.org/dataset/sim_224/manifest.json) lists 14.1 GB, 5,588 training episodes, and 287 validation episodes. Pass an absolute cache path as the second argument to store the archive there and use that path's `index` subdirectory as `--data`. The `sim-data` mode writes conventional extracted `train_sim` and `val_sim` folders.

For a 100-demo pilot, stop any active full download and run `bash scripts/fetch_abc.sh sim-pilot data/bottles-sim`. It resumes the partial archive in that directory and stops once 100 complete training demonstrations are available. Use `--data data/bottles-sim/pilot-100 --data-domain sim`. The pilot keeps 90 demos for training and uses a fixed 10-demo holdout from the same archive prefix. The saved partial archive can later be resumed with `sim-index` and the same directory.

### 500-demo training and recovery fine-tune

```bash
bash scripts/train_sim_recovery.sh /path/to/experiment-storage looped
```

This extends the same bottle archive to 500 demonstrations and keeps the original holdout episodes held out. The run trains for 40,000 updates at a 224-pixel input size, beginning at a learning rate of `1e-4` and dropping to `3e-5` after 10,000 updates. A second stage fine-tunes for 3,000 updates on live MuJoCo renders of successful training trajectories. The buffer emphasizes gripper transitions and includes views and robot states rendered after small joint perturbations. The original demonstrated commands remain the targets. The buffer uses about 1.4 GB for 4,096 rendered observations.

The run finishes with closed-loop videos, ABC success, and final bottle counts for seeds 0–4. The script uses four decoder passes for the looped variant by default. Run it with `act` to compare against vanilla ACT using the same data, schedule, rendered buffer, and seeds. The training and fine-tuning recipe was informed by the [ABC ACT reference](https://github.com/vovw/abc-act/blob/main/docs/act-training.md).

Use `python3 scripts/compare_sim.py LOOPED_SUMMARY.json ACT_SUMMARY.json` to check matching training settings and seeds, report whether looped ACT finished with at least three bottles on every seed, and compare final counts against vanilla ACT. Use a fresh shared seed range for confirmatory rollouts after choosing a checkpoint and rollout settings.

The fine-tuning runner keeps model-only snapshots at updates 1,000, 2,000, and 3,000. To choose among them by the minimum and mean final bottle counts on development seeds 100–102, then record the winner on confirmation seeds 200–204:

```bash
python scripts/select_sim_checkpoint.py runs/looped-sim-500-depth4/tuned/step-*.pt \
  --out runs/looped-sim-500-depth4/selection
```

For a matched comparison, apply the same selection rule, candidate steps, and seed ranges to both variants. Compare their `selection/confirm/summary.json` files.

To isolate the effect of repeated passes at inference, evaluate one fixed looped checkpoint at several depths on the same development seeds:

```bash
RUN=runs/looped-sim-500-depth4
for depth in 1 2 4 6; do
  python -m act_looped sim "$RUN/tuned/last.pt" --loop-depth "$depth" \
    --seed 100 --episodes 3 --execute-actions 5 --no-video --out "$RUN/depth-$depth" || break
done
```

The one-pass result here uses weights trained with recurrence. A separately trained `act` checkpoint supplies the vanilla baseline.

For the camera-ID experiment, run `bash scripts/train_sim_recovery.sh /path/to/experiment-storage looped 4 --camera-ids` after the original 500-demo run. The command warm-starts from its base checkpoint and adds one learned identity embedding to the features of each camera. It trains on the 500-demo split for 12,000 more updates, then runs the same rendered-data fine-tuning and raw-policy simulator evaluation in a separate `-camera-ids` run directory. Existing checkpoints without camera IDs still load with their original model. Enable camera IDs on both variants if evaluating the effect of looping in the camera-tagged architecture.

For a grasp diagnostic, pass `--trace-gripper` to write the executed and measured jaw positions as well as every predicted jaw command in each chunk. The plan CSV marks which predictions were executed. Compare a default rollout with `--gripper-hold-steps 15 --gripper-release-steps 5` on the same seed to test the effect of short close pulses. This optional simulator controller waits for a near-close prediction, holds the jaw across replans for at least 15 actions, and releases after five consecutive near-open predictions. Use the same controller settings when comparing architectures.

### Offline replay videos

```bash
python -m act_looped benchmark --data data/bottles --samples 2048 \
  --out runs/looped/eval.json runs/looped/last.pt
python -m act_looped video --data data/bottles --episodes 3 \
  --out runs/looped/videos runs/looped/last.pt
```

Use the same dataset path used for training. The videos show recorded validation footage and overlay the policy's predicted joint and gripper commands against the recorded commands. The policy predicts a chunk from the recorded observation every 20 frames by default. Set `--execute-actions` to choose a shorter interval. The camera footage always follows the recorded demonstration. `summary.json` reports action errors for the videos under this replanning schedule.

## References

- [Original ACT paper and implementation](https://github.com/tonyzhaozh/act)
- [LeRobot ACT baseline, v0.4.4](https://github.com/huggingface/lerobot/tree/v0.4.4/src/lerobot/policies/act)
- [ABC project and dataset](https://abc.bot/)
- [vovw/abc-act bottle-placement experiment](https://github.com/vovw/abc-act)
- [Recurrent-Depth VLA](https://arxiv.org/abs/2602.07845)

## Validation Episode Replay

Offline evaluation of ACT-Looped on the ABC validation dataset
at the 10,000-step checkpoint.

Recorded and predicted commands across all 14 action dimensions
are visualized alongside synchronized camera footage.

- **Cyan:** Recorded commands
- **Purple:** ACT-Looped predictions

https://github.com/user-attachments/assets/ead3475f-bf2b-46eb-b69d-afa88a7d733e

