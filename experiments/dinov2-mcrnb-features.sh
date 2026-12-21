#!/usr/bin/env bash
# Dev diagnostic, branch dev/top1-features (not a stage run): bank vs regime. PadChest + VinDr features of DINOv2 MCRNB
# v1-34054 (ProtoSSL MCRNB v2-33744's recipe with the bank off) at ProtoSSL MCRNB's trajectory epochs 2 4 6 10 16 24
# 34 50 66 80 100, for the backbone probe (trajprobe.py) and readout (traj.py) against ProtoSSL MCRNB. Plain backbones
# read with v2-33744's ViT config + CXR preprocessing; the final also gives the DINO-head bottleneck. One 1-GPU job,
# publishing to the same folder as top1-features.sh (/shared/gpudata/songs1/protossl-rad-shared/dev/2026-12-21-top1-features/).
set -euo pipefail
cd "$(dirname "$0")/.."
DINO=/shared/gpudata/songs1/protossl-dino-shared/runs/seed0/pretrain/dinov2-mcrnb
# the trajectory exports are written after the run finishes
[ -f $DINO/learn-backbone/v1-34054/teacher_checkpoint.pth ] && [ -f $DINO/trajectory-exports/v1-34054/sha256.txt ] ||
  { echo "DINOv2 MCRNB v1-34054 final or trajectory exports missing" >&2; exit 1; }
slurm/submit.sh --parsable --gres=gpu:1 --mem=128G -- python dev/top1_features.py \
  --models dinov2-mcrnb-ep{002,004,006,010,016,024,034,050,066,080,100}
