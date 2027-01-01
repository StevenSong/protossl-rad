#!/usr/bin/env bash
# SupProto MCRNB on the frontal-only data manifest (mcrnb-frontal-v1, label set intersection10) at two budgets, 10 and
# 20 epochs, each a complete schedule of its own length; which one is used is decided afterwards, on downstream val.
# As experiments/supproto-mcrnb.sh except for the manifest and the number of epochs:
#   - the run setup of ProtoSSL MCRNB's frontal runs (dinov2-protossl, pretrain/protossl-mcrnb-frontal-*): 2 whole
#     nodes x 4 GPUs x 80 = a global batch of 640, epochs of ceil(622,482 / 640) = 973 iterations (9,730 and 19,460 in
#     total), drop path 0.1, 10 labels x 200 = 2,000 prototypes, an extra export every 2 epochs
#   - SupProto's (ProtoViT's) own method: its losses, its optimizers with its learning rates unscaled, and its schedule
#     in its proportions (5 warm + 10 joint epochs, StepLR x0.1 after 5 joint epochs: a third each), to the epoch:
#     10 epochs = 3 warm + 4 joint + 3 joint at lr x0.1, 20 epochs = 7 warm + 7 joint + 6 joint at lr x0.1; plus
#     ProtoSSL's subprototype cap (0.9) and coherence margin (0.3)
# Per budget, as stage runs of pretrain/supproto-mcrnb-frontal-<10|20>ep at seed 0: learn-prototypes-supervised (2 whole
# nodes, any pair: every node has mcrnb-v1's image cache, which holds these images) -> project-prototypes-supervised
# (ProtoViT's class-restricted push over the training images, 1 GPU) -> verify_runs. The budgets don't depend on each
# other. A stage whose latest run has the same options, inputs and code is skipped. Check each projection's
# source_reproduced in its metrics.jsonl, and in each learn job's log the NCCL rings: the cross-socket hops inside a
# node (1->2, 5->6) must be SHM/direct, never NET.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
SEED=0
MCRNB="--data-manifest $SHARED/data-manifests/mcrnb-frontal-v1 --labels intersection10
  --dataset chexpertplus /opt/gpudata/cxr/chexpertplus --dataset mimic-cxr /opt/gpudata/cxr/mimic-cxr
  --dataset rexgradient /opt/gpudata/cxr/rexgradient --dataset chestx-ray14 /opt/gpudata/cxr/chestx-ray14
  --dataset brax /opt/gpudata/cxr/brax"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
LEARN="--n-prototypes-per-label 200 --batch-size-per-gpu 80 --drop-path-rate 0.1"
# epochs, warm epochs, joint epochs, joint epochs before the lr step
BUDGETS="10 3 7 4
20 7 13 7"
[ -d $SHARED/data-manifests/mcrnb-frontal-v1 ] ||
  { echo "mcrnb-frontal-v1 isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }

while read -r epochs warm joint step; do
  run=pretrain/supproto-mcrnb-frontal-${epochs}ep
  out=$SHARED/runs/seed$SEED/$run
  # the final export (the last epoch) is the stage's protossl_export.pth
  l=$(s -N2 --ntasks-per-node=4 --gres=gpu:4 -- slurm/trainer.sh $run $SEED \
    --pipeline-stage learn-prototypes-supervised $MCRNB $LEARN --pretrained-weights $DINOV2 \
    --warm-epochs $warm --joint-epochs $joint --joint-lr-step-epochs $step \
    --export-epochs $(seq -s ' ' 2 2 $((epochs - 2))))
  p=$(s -d afterok:$l -N1 --ntasks-per-node=1 --gres=gpu:1 -- slurm/trainer.sh $run $SEED \
    --pipeline-stage project-prototypes-supervised $MCRNB \
    --pretrained-weights $out/learn-prototypes-supervised/latest/protossl_export.pth)
  v=$(s -d afterok:$p --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs \
    $out/learn-prototypes-supervised/latest $out/project-prototypes-supervised/latest)
  echo "$run learn $l project $p verify $v"
done <<<"$BUDGETS"
