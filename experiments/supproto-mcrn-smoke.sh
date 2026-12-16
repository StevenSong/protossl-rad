#!/usr/bin/env bash
# Smoke test of experiments/supproto-mcrn.sh's chain, as stage runs of pretrain/supproto-mcrn-smoke at seed 0: the
# same data, options and placement (learn-prototypes-supervised on kg35-nvl03 + nvl04 x 4 GPUs x 40, then
# project-prototypes-supervised on one node's 4 GPUs, then verify_runs), but 1 warm + 1 joint epoch with every loop
# capped at 20 batches (training, validation, the projection) and an extra export after epoch 1. It checks the 2-node
# launch: in the learn job's log, the NCCL rings' cross-socket hops inside a node (1->2, 5->6) must be SHM/direct,
# never NET, and each node's ranks on the GPUs of the "rank N: GPU" lines (odd node reversed).
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
SEED=0
RUN=pretrain/supproto-mcrn-smoke
MCRN="--data-manifest $SHARED/data-manifests/mcrn-v1 --labels intersection10
  --dataset chexpertplus /opt/gpudata/cxr/chexpertplus --dataset mimic-cxr /opt/gpudata/cxr/mimic-cxr
  --dataset rexgradient /opt/gpudata/cxr/rexgradient --dataset chestx-ray14 /opt/gpudata/cxr/chestx-ray14"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
LEARN="--n-prototypes-per-label 205 --batch-size-per-gpu 40 --drop-path-rate 0.1
  --warm-epochs 1 --joint-epochs 1 --joint-lr-step-epochs 1 --export-epochs 1"
CAP="--max-batches 20"
runs=$SHARED/runs/seed$SEED/$RUN
[ -d $SHARED/data-manifests/mcrn-v1 ] ||
  { echo "mcrn-v1 isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }

l=$(s -N2 -w kg35-nvl03,kg35-nvl04 --ntasks-per-node=4 --gres=gpu:4 -- slurm/trainer.sh $RUN $SEED \
  --pipeline-stage learn-prototypes-supervised $MCRN $LEARN $CAP --pretrained-weights $DINOV2)
p=$(s -d afterok:$l -N1 --ntasks-per-node=4 --gres=gpu:4 -- slurm/trainer.sh $RUN $SEED \
  --pipeline-stage project-prototypes-supervised $MCRN $CAP \
  --pretrained-weights $runs/learn-prototypes-supervised/latest/protossl_export.pth)
v=$(s -d afterok:$p --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs \
  $runs/learn-prototypes-supervised/latest $runs/project-prototypes-supervised/latest)
echo "learn $l project $p verify $v"
