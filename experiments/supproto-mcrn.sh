#!/usr/bin/env bash
# SupProto MCRN: the SupProto method on the MCRN pretraining data (data manifest mcrn-v1, label set intersection10),
# matched to ProtoSSL MCRN's run (dinov2-protossl job 33107) except where the setting is part of the training method:
#   - the same run setup: 2 whole nodes x 4 GPUs x 40 = a global batch of 320, 50 epochs of ceil(603,176 / 320) =
#     1,885 iterations (--no-drop-last; ProtoViT drops the last partial batch), 94,250 iterations, drop path 0.1
#     linear in depth (also ProtoViT's DeiT backbones'), 10 labels x 205 = 2,050 prototypes (ProtoSSL MCRN: 2,048),
#     and extra exports at the end of the epochs of ProtoSSL MCRN's trajectory exports (its teacher checkpoints at
#     iteration epochs x 1,885 - 1)
#   - SupProto's (ProtoViT's) own method: its optimizers and 17 warm + 33 joint epochs with StepLR, its losses with
#     the orthogonality loss (no subprototype or token KoLeo, no usage term, no per-source Sinkhorn-Knopp, no
#     projector), plus ProtoSSL's subprototype cap (0.9) and coherence margin (0.3) as SupProto MCR
# learn-prototypes-supervised (2 nodes) -> project-prototypes-supervised (ProtoViT's class-restricted push over the
# training images, one node's 4 GPUs as SupProto MCR) as stage runs of pretrain/supproto-mcrn at seed 0, then
# verify_runs. A stage whose latest run has the same options, inputs and code is skipped. Check the projection's
# source_reproduced in its metrics.jsonl, and in the learn job's log the NCCL rings: the cross-socket hops inside a
# node (1->2, 5->6) must be SHM/direct, never NET.
#
#   experiments/supproto-mcrn.sh [--smoke]
#
# --smoke: the same chain as pretrain/supproto-mcrn-smoke, 1 warm + 1 joint epoch of 20 batches (every loop capped:
# validation and the projection too), an extra export after epoch 1. Run it first: it checks the 2-node launch.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
SEED=0
MCRN="--data-manifest $SHARED/data-manifests/mcrn-v1 --labels intersection10
  --dataset chexpertplus /opt/gpudata/cxr/chexpertplus --dataset mimic-cxr /opt/gpudata/cxr/mimic-cxr
  --dataset rexgradient /opt/gpudata/cxr/rexgradient --dataset chestx-ray14 /opt/gpudata/cxr/chestx-ray14"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
LEARN="--n-prototypes-per-label 205 --batch-size-per-gpu 40 --no-drop-last --drop-path-rate 0.1"
case ${1:-} in
  "")
    RUN=pretrain/supproto-mcrn
    # ProtoSSL MCRN's trajectory exports (dinov2-protossl handoff 2026-12-14-mcrn-bank-projector/10); the final
    # export (epoch 50) is the stage's protossl_export.pth
    LEARN="$LEARN --export-epochs 2 4 6 8 10 14 20 26 32 38 44"
    CAP=
    ;;
  --smoke)
    RUN=pretrain/supproto-mcrn-smoke
    LEARN="$LEARN --warm-epochs 1 --joint-epochs 1 --joint-lr-step-epochs 1 --export-epochs 1"
    CAP="--max-batches 20"
    ;;
  *)
    echo "usage: experiments/supproto-mcrn.sh [--smoke]" >&2
    exit 1
    ;;
esac
runs=$SHARED/runs/seed$SEED/$RUN
[ -d $SHARED/data-manifests/mcrn-v1 ] ||
  { echo "mcrn-v1 isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }

l=$(s -N2 --ntasks-per-node=4 --gres=gpu:4 -- slurm/trainer.sh $RUN $SEED \
  --pipeline-stage learn-prototypes-supervised $MCRN $LEARN $CAP --pretrained-weights $DINOV2)
p=$(s -d afterok:$l -N1 --ntasks-per-node=4 --gres=gpu:4 -- slurm/trainer.sh $RUN $SEED \
  --pipeline-stage project-prototypes-supervised $MCRN $CAP \
  --pretrained-weights $runs/learn-prototypes-supervised/latest/protossl_export.pth)
v=$(s -d afterok:$p --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs \
  $runs/learn-prototypes-supervised/latest $runs/project-prototypes-supervised/latest)
echo "$RUN: learn $l project $p verify $v"
