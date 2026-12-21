#!/usr/bin/env bash
# Dev diagnostic, branch dev/top1-features (not a stage run): PadChest + VinDr features along two ProtoSSL trajectories,
# at matched epochs, for the readout / top-1 tests (when does finding structure drop, and does frontal-only MCRN keep
# it?): ProtoSSL MCRNB v2-33744 at epochs 2 4 6 10 16 24 34 50 80 100 and ProtoSSL MCRN v1-33107 at 2 4 6 10 16 24 34
# 50 (dev/top1_features.py MODELS). Two 1-GPU jobs, one per trajectory, publishing to the same folder as
# experiments/top1-features.sh (/shared/gpudata/songs1/protossl-rad-shared/dev/2026-12-21-top1-features/).
set -euo pipefail
cd "$(dirname "$0")/.."
s() { slurm/submit.sh --parsable --gres=gpu:1 --mem=128G "$@"; }
a=$(s -- python dev/top1_features.py --models protossl-mcrnb-ep{002,004,006,010,016,024,034,050,080,100})
b=$(s -- python dev/top1_features.py --models protossl-mcrn-ep{002,004,006,010,016,024,034,050})
echo "$a $b"
