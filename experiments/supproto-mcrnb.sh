#!/usr/bin/env bash
# SupProto MCRNB: the SupProto method on the MCRNB pretraining data (data manifest mcrnb-v1: MCRN + BRAX, every view;
# label set intersection10), matched to ProtoSSL MCRNB's run (dinov2-protossl, handoff thread
# 2026-12-17-rad-dino-budget-pretraining) except where the setting is part of the training method:
#   - the same run setup: 2 whole nodes x 4 GPUs x 80 = a global batch of 640, 100 epochs of ceil(828,501 / 640) =
#     1,295 iterations (the trainer keeps the last partial batch, 341 images; ProtoViT drops it), 129,500 iterations,
#     drop path 0.1 linear in depth, 10 labels x 200 = 2,000 prototypes (ProtoSSL MCRNB: 2,000), and extra exports
#     every 2 epochs, the checkpoint selection's candidates if selection is kept (as SupProto MCRN's)
#   - SupProto's (ProtoViT's) own method, as SupProto MCRN: its optimizers with ProtoViT's shipped learning rates,
#     unscaled (the user, 2026-12-17: ProtoViT tuned them at batch 128 on 1 GPU; SupProto MCR and MCRN used them at
#     320), its warm and joint stages in ProtoViT's proportions (5 warm + 10 joint epochs, StepLR x0.1 after 5 joint
#     epochs) over 100 epochs: 34 warm + 66 joint, StepLR after 34 joint epochs; its losses with the orthogonality
#     loss (no subprototype or token KoLeo, no usage term, no per-source Sinkhorn-Knopp, no projector), plus
#     ProtoSSL's subprototype cap (0.9) and coherence margin (0.3)
# learn-prototypes-supervised (2 nodes, pinned to kg35-nvl03 + nvl04 as SupProto MCRN) ->
# project-prototypes-supervised (ProtoViT's class-restricted push over the training images, on 1 GPU) as stage runs
# of pretrain/supproto-mcrnb at seed 0, then verify_runs. A stage whose latest run has the same options, inputs and
# code is skipped. Check the projection's source_reproduced in its metrics.jsonl, and in the learn job's log the NCCL
# rings: the cross-socket hops inside a node (1->2, 5->6) must be SHM/direct, never NET. Run
# experiments/supproto-mcrnb-smoke.sh first; the image cache of mcrnb-v1 must be on both nodes
# (experiments/image-cache-mcrnb.sh).
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
SEED=0
RUN=pretrain/supproto-mcrnb
MCRNB="--data-manifest $SHARED/data-manifests/mcrnb-v1 --labels intersection10
  --dataset chexpertplus /opt/gpudata/cxr/chexpertplus --dataset mimic-cxr /opt/gpudata/cxr/mimic-cxr
  --dataset rexgradient /opt/gpudata/cxr/rexgradient --dataset chestx-ray14 /opt/gpudata/cxr/chestx-ray14
  --dataset brax /opt/gpudata/cxr/brax"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
# the selection candidates: every 2 epochs; the final export (epoch 100) is the stage's protossl_export.pth
LEARN="--n-prototypes-per-label 200 --batch-size-per-gpu 80 --drop-path-rate 0.1
  --warm-epochs 34 --joint-epochs 66 --joint-lr-step-epochs 34 --export-epochs $(seq -s ' ' 2 2 98)"
runs=$SHARED/runs/seed$SEED/$RUN
[ -d $SHARED/data-manifests/mcrnb-v1 ] ||
  { echo "mcrnb-v1 isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }

l=$(s -N2 -w kg35-nvl03,kg35-nvl04 --ntasks-per-node=4 --gres=gpu:4 -- slurm/trainer.sh $RUN $SEED \
  --pipeline-stage learn-prototypes-supervised $MCRNB $LEARN --pretrained-weights $DINOV2)
p=$(s -d afterok:$l -N1 --ntasks-per-node=1 --gres=gpu:1 -- slurm/trainer.sh $RUN $SEED \
  --pipeline-stage project-prototypes-supervised $MCRNB \
  --pretrained-weights $runs/learn-prototypes-supervised/latest/protossl_export.pth)
v=$(s -d afterok:$p --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs \
  $runs/learn-prototypes-supervised/latest $runs/project-prototypes-supervised/latest)
echo "learn $l project $p verify $v"
