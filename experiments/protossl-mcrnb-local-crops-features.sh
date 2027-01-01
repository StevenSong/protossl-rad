#!/usr/bin/env bash
# Dev diagnostic, branch dev/top1-features (not a stage run): PadChest + VinDr features of two ProtoSSL MCRNB runs that change
# only the local crops of the run without the token KoLeo (8 x 196 px), for the val readouts of the bank, all on CPU.
# - 4 x 294 px: do larger local crops help with small, faint findings?
# - 4 x 196 px: its control, fewer crops at the same size.
# - SupProto MCRNB ep038, the reference, whose features so far are bf16 only.
# Each in fp32, the trained bank and three random rotations of it, as the run without the token KoLeo already is. Three
# independent 1-GPU jobs, publishing to the same folder
# (/shared/gpudata/songs1/protossl-rad-shared/dev/2026-12-21-top1-features/).
set -euo pipefail
cd "$(dirname "$0")/.."
s() { slurm/submit.sh --parsable --gres=gpu:1 --mem=128G -- python dev/top1_features.py --models "$@"; }
run=protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo
ids=$(s $run-local4x294-ep020-rotated)
ids+=" $(s $run-local4x196-ep020-rotated)"
ids+=" $(s supproto-mcrnb-ep038-rotated)"
echo "$ids"
