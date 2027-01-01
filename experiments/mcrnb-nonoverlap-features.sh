#!/usr/bin/env bash
# Dev diagnostic, branch dev/top1-features (not a stage run): features of the two MCRNB models, ProtoSSL's kept run
# (v1-34118, no token KoLeo) and SupProto MCRNB (the 20-epoch run on mcrnb-frontal-v1, latent bank), on train and val of
# the semantically non-overlapping pair, CheXchoNet and MIDRC SCCM VIRUS, for the top-k and full-bank readouts on val next
# to the pila / rila ones of experiments/mcrnb-nonoverlap-val.sh (main). And SupProto MCRNB's on PadChest + VinDr, which
# ProtoSSL's run already has. Each in fp32, the trained bank and three random rotations of it. Five independent 1-GPU
# jobs, publishing to the same folder
# (/shared/gpudata/songs1/protossl-rad-shared/dev/2026-12-21-top1-features/).
set -euo pipefail
cd "$(dirname "$0")/.."
s() { slurm/submit.sh --parsable --gres=gpu:1 --mem=128G -- python dev/top1_features.py --models $1 --sets "${@:2}"; }
PROTOSSL=protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-ep020-rotated
SUPPROTO=supproto-mcrnb-frontal-20ep-ep020-rotated
ids=""
for model in $PROTOSSL $SUPPROTO; do
  for name in chexchonet midrc-sccm-virus; do ids+=" $(s $model $name)"; done
done
ids+=" $(s $SUPPROTO padchest vindr)"
echo "${ids# }"
