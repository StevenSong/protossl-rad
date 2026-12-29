#!/usr/bin/env bash
# Dev diagnostic, branch dev/top1-features (not a stage run): which recipe setting makes the DINO head drop findings?
# PadChest + VinDr features of the four 20-epoch DINOv2 MCRNB arms (base / centering / momentum / lr, mcrnb-frontal-v1)
# at epochs 2 4 ... 20, plus DINOv2 MCRNB-all v1-34054 at the epochs dinov2-mcrnb-features.sh left out (8 12 14 18 20),
# for the val readouts of the head (top-1, bottleneck probe, matched count) and the backbone probe, all on CPU. One 1-GPU
# job, publishing to the same folder (/shared/gpudata/songs1/protossl-rad-shared/dev/2026-12-21-top1-features/).
set -euo pipefail
cd "$(dirname "$0")/.."
slurm/submit.sh --parsable --gres=gpu:1 --mem=128G -- python dev/top1_features.py \
  --models dinov2-mcrnb-screen-{base,centering,momentum,lr}-ep{002,004,006,008,010,012,014,016,018,020} \
  dinov2-mcrnb-ep{008,012,014,018,020}
