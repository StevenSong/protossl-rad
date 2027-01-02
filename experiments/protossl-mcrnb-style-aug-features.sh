#!/usr/bin/env bash
# Dev diagnostic, branch dev/top1-features (not a stage run): PadChest + VinDr features for the val readout of the style
# augmentation run's bank (v1-34168: random tone curve and random gains per frequency band on the training crops, else
# the run without the token KoLeo, v1-34118): does it read the scanner less at the same findings?
# - the run itself
# - SupProto MCRNB (the 20-epoch run on mcrnb-frontal-v1, latent bank), the reference; v1-34118's are already there
# Each in fp32, the trained bank and three random rotations of it. Two independent 1-GPU jobs, publishing to the same
# folder (/shared/gpudata/songs1/protossl-rad-shared/dev/2026-12-21-top1-features/). On padchest-v3 and vindr-v3, as
# every model there: they hold every image of padchest-v5 and vindr-v5, whose images and labels the readout picks.
set -euo pipefail
cd "$(dirname "$0")/.."
s() { slurm/submit.sh --parsable --gres=gpu:1 --mem=128G -- python dev/top1_features.py --sets padchest vindr --models "$@"; }
ids=$(s protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-style-aug-ep020-rotated)
ids+=" $(s supproto-mcrnb-frontal-20ep-ep020-rotated)"
echo "$ids"
