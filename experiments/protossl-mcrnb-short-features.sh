#!/usr/bin/env bash
# Dev diagnostic, branch dev/top1-features (not a stage run): does a complete short schedule, or a slower teacher, keep the
# findings in ProtoSSL's bank? PadChest + VinDr features of ProtoSSL MCRNB runs A (20 epochs, teacher momentum 0.992), B
# (20, 0.998) and C (10, 0.992) on mcrnb-frontal-v1, every 2 epochs up to each run's published bank, for the val readouts
# of the bank (top-1, full-bank probe) and the backbone probe, all on CPU. Five independent 1-GPU jobs of 5 models each,
# for speed, publishing to the same folder
# (/shared/gpudata/songs1/protossl-rad-shared/dev/2026-12-21-top1-features/).
set -euo pipefail
cd "$(dirname "$0")/.."
s() { slurm/submit.sh --parsable --gres=gpu:1 --mem=128G -- python dev/top1_features.py --models "$@"; }
ids=""
for run in 20ep-m0.992 20ep-m0.998; do
  ids+=" $(s protossl-mcrnb-frontal-$run-ep{002,004,006,008,010})"
  ids+=" $(s protossl-mcrnb-frontal-$run-ep{012,014,016,018,020})"
done
ids+=" $(s protossl-mcrnb-frontal-10ep-m0.992-ep{002,004,006,008,010})"
echo "$ids"
