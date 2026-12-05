#!/usr/bin/env bash
# One-time move to stage runs (protossl_rad.tools.stage_runs). The outputs of the old layout (train/<job-id>/, and the
# label sets the data manifests replaced) move to archive/. SupProto MCR's training run, job 31564 (at 1fdefa9, before
# the stage names and data manifests), is then copied in as experiments/supproto-mcr.sh's learn-prototypes-supervised
# run v1-31564: its pre-push export (as protossl_export.pth) and metrics.jsonl, not its push, which predates the chain
# renumbering (supproto-mcr.sh projects it again). stage_runs adopt first checks that the export was trained with
# these options, which are supproto-mcr.sh's: the same DINOv2 weights, mcr-v2's image set and chexbert14 labels, the
# trainer's default config. If supproto-mcr.sh's options differ, its learn stage trains again instead of SKIP.
# Submit this once; adopt refuses a stage dir that has runs.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
MCR="--data-manifest $SHARED/data-manifests/mcr-v2 --labels chexbert14 --dataset chexpertplus /opt/gpudata/cxr/chexpertplus
  --dataset mimic-cxr /opt/gpudata/cxr/mimic-cxr --dataset rexgradient /opt/gpudata/cxr/rexgradient"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
STAGE=$SHARED/runs/seed0/pretrain/supproto-mcr/learn-prototypes-supervised
OLD=$SHARED/archive/train/31564

m=$(s --cpus-per-task=2 --mem=4G -- bash -c "set -euo pipefail; mkdir -p $SHARED/archive
  for d in train label-sets; do [ ! -e $SHARED/\$d ] || mv -n $SHARED/\$d $SHARED/archive/; done
  ls -l $SHARED/archive")
a=$(s -d afterok:$m --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.stage_runs adopt $STAGE \
  --job-id 31564 --file $OLD/protossl_export_prepush.pth protossl_export.pth --file $OLD/metrics.jsonl metrics.jsonl \
  -- protossl_rad.trainer --seed 0 --pipeline-stage learn-prototypes-supervised $MCR --pretrained-weights $DINOV2)
echo "archive $m adopt $a"
