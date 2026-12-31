#!/usr/bin/env bash
# Dev diagnostic, branch dev/top1-features (not a stage run): PadChest + VinDr features of three ProtoSSL MCRNB runs that each
# change run B (protossl-mcrnb-frontal-20ep-m0.998), every 2 epochs up to each published bank, for the val readouts of the
# bank and the backbone, all on CPU.
# - no token KoLeo: does the term that pushes patch tokens apart cost the bank findings? Read first. With the rotated-bank
#   control of this run and of B: how much of a readout comes from the tokens alone, without a trained bank? The control
#   and both trained banks in fp32, because bf16 distorts B's bank much more than this run's.
# - 224 / 98 px crops, and the same at batch 1,280 (teacher momentum 0.996): does a bank trained at 224 px hold up?
# Seven independent 1-GPU jobs, publishing to the same folder
# (/shared/gpudata/songs1/protossl-rad-shared/dev/2026-12-21-top1-features/).
set -euo pipefail
cd "$(dirname "$0")/.."
s() { slurm/submit.sh --parsable --gres=gpu:1 --mem=128G -- python dev/top1_features.py --models "$@"; }
run=protossl-mcrnb-frontal
ids=$(s $run-20ep-m0.998-ep020-rotated $run-20ep-m0.998-no-token-koleo-ep020-rotated)
for r in 20ep-m0.998-no-token-koleo 20ep-m0.998-224px 20ep-m0.996-224px-b1280; do
  ids+=" $(s $run-$r-ep{002,004,006,008,010})"
  ids+=" $(s $run-$r-ep{012,014,016,018,020})"
done
echo "$ids"
