#!/usr/bin/env bash
# SupProto MCR's projected bank, rila's input. project-prototypes-supervised (ProtoViT's class-restricted push, with
# the chain renumbering and tie tolerance) runs on the latent bank of the SupProto MCR training run (protossl-rad
# train/31564, pre-push export), over mcr-v2's training images with label set chexbert14, on one node's 4 GPUs. That
# run's own push predates the renumbering, so it isn't used. Output:
# protossl-rad-shared/runs/<job-id>/project-prototypes-supervised/protossl_export.pth, which rila-brax.sh pins. Check
# the projection record's source_reproduced in its metrics.jsonl (the tie tolerance under bf16).
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
EXPORT=/shared/gpudata/songs1/protossl-rad-shared/train/31564/protossl_export_prepush.pth
EXPORT_SHA256=c397ec48fd4cdf1fdb211e49d4f91e6a4bf2d7a71bbc830166aab48f36c8d963
MANIFEST=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcr-v2
MANIFEST_SHA256=  # its provenance.json sha256, from experiments/build-data-manifests.sh's build log
[[ -n $MANIFEST_SHA256 ]] || { echo "pin mcr-v2 first (MANIFEST_SHA256)" >&2; exit 1; }
DATA="--data-manifest $MANIFEST --data-manifest-sha256 $MANIFEST_SHA256 --labels chexbert14
  --dataset chexpertplus /opt/gpudata/cxr/chexpertplus --dataset mimic-cxr /opt/gpudata/cxr/mimic-cxr
  --dataset rexgradient /opt/gpudata/cxr/rexgradient"

j=$(s -N1 --ntasks-per-node=4 --gres=gpu:4 -- slurm/trainer.sh --pipeline-stage project-prototypes-supervised $DATA \
  --pretrained-weights $EXPORT --pretrained-weights-sha256 $EXPORT_SHA256)
echo "project $j"
