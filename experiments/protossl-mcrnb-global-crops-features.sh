#!/usr/bin/env bash
# Dev diagnostic, branch dev/top1-features (not a stage run): PadChest + VinDr features for the val readout of the bank
# of the run with larger global crops (v1-34169: 80 to 100% of the image instead of 50 to 100%, else v1-34118's recipe):
# does it help with findings at the edges of the lungs? In fp32, the trained bank and three random rotations of it, as
# the models it is compared with (experiments/protossl-mcrnb-style-aug-features.sh). One 1-GPU job, publishing to
# /shared/gpudata/songs1/protossl-rad-shared/dev/2026-12-21-top1-features/. While the export isn't published yet, the
# job waits for its training job.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-global-scale-0.8
TRAINING=34169
EXPORT=/shared/gpudata/songs1/protossl-dino-shared/runs/seed0/pretrain/$RUN/learn-prototypes/v1-$TRAINING/protossl_export.pth
wait=""
[ -f $EXPORT ] || wait="-d afterok:$TRAINING"
slurm/submit.sh --parsable --kill-on-invalid-dep=yes $wait --gres=gpu:1 --mem=128G -- python dev/top1_features.py \
  --sets padchest vindr --models $RUN-ep020-rotated
