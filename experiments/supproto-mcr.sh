#!/usr/bin/env bash
# SupProto MCR, ProtoSSL's SupProto arm on the pretraining data (data manifest mcr-v2, label set chexbert14):
# learn-prototypes-supervised (ProtoViT's warm and joint stages from the ImageNet DINOv2 ViT-B/14, the trainer's
# defaults: 17 + 33 epochs at 4 GPUs x 80) -> project-prototypes-supervised (ProtoViT's class-restricted push, with
# the chain renumbering and tie tolerance) over the training images, both on one node's 4 GPUs, as stage runs of
# pretrain/supproto-mcr at seed 0. A stage whose latest run has the same options and inputs is skipped: the learn
# stage is job 31564's export (experiments/adopt-supproto-mcr.sh, run that first), so only the projection runs. Last,
# verify_runs checks both outputs against the inputs they recorded. Check the projection's source_reproduced (the tie
# tolerance under bf16) in its metrics.jsonl.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
SEED=0
RUN=pretrain/supproto-mcr
MCR="--data-manifest $SHARED/data-manifests/mcr-v2 --labels chexbert14 --dataset chexpertplus /opt/gpudata/cxr/chexpertplus
  --dataset mimic-cxr /opt/gpudata/cxr/mimic-cxr --dataset rexgradient /opt/gpudata/cxr/rexgradient"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
runs=$SHARED/runs/seed$SEED/$RUN
[ -d $SHARED/data-manifests/mcr-v2 ] ||
  { echo "mcr-v2 isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
[ -e $runs/learn-prototypes-supervised/latest ] ||
  { echo "31564 isn't adopted: run experiments/adopt-supproto-mcr.sh first (or this trains it again)" >&2; exit 1; }

node="-N1 --ntasks-per-node=4 --gres=gpu:4"
l=$(s $node -- slurm/trainer.sh $RUN $SEED --pipeline-stage learn-prototypes-supervised $MCR \
  --pretrained-weights $DINOV2)
p=$(s -d afterok:$l $node -- slurm/trainer.sh $RUN $SEED --pipeline-stage project-prototypes-supervised $MCR \
  --pretrained-weights $runs/learn-prototypes-supervised/latest/protossl_export.pth)
v=$(s -d afterok:$p --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs \
  $runs/learn-prototypes-supervised/latest $runs/project-prototypes-supervised/latest)
echo "learn $l project $p verify $v"
