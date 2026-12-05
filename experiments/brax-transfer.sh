#!/usr/bin/env bash
# Frozen transfer of both pretrained banks to BRAX (manifest brax-v1, label set chexpert14), ProtoSSL's ila
# experiments: pila from ProtoSSL MCR's final export (protossl-dino train/31391), rila from SupProto MCR's projected
# bank. That bank is projected first: project-prototypes-supervised (ProtoViT's class-restricted push, with the chain
# renumbering and tie tolerance) of the SupProto MCR training run's pre-push export (protossl-rad train/31564, whose
# own push predates the renumbering), over mcr-v2's training images with label set chexbert14, on one node's 4 GPUs.
# Each transfer is one 1-GPU slurm/ila.sh chain per training set (learn-prototype-assignments, 14 per label ->
# project-prototypes-supervised -> compute-embeddings -> linear probe): the full train split and ProtoSSL's nested
# data subsets 4096 ... 256, with val and test whole in every job (brax-v1's subset 8192 is left out: on a log-2 axis
# it's next to the full 9,574). Last, verify_runs checks every output against the inputs it recorded. Needs mcr-v2
# and brax-v1 (experiments/data-manifests.sh). Check each projection record's source_reproduced (the tie tolerance
# under bf16).
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
PROTOSSL_MCR=/shared/gpudata/songs1/protossl-dino-shared/train/31391/protossl_export_training_78399.pth
SUPPROTO_MCR=$SHARED/train/31564/protossl_export_prepush.pth
MCR="--data-manifest $SHARED/data-manifests/mcr-v2 --labels chexbert14 --dataset chexpertplus /opt/gpudata/cxr/chexpertplus
  --dataset mimic-cxr /opt/gpudata/cxr/mimic-cxr --dataset rexgradient /opt/gpudata/cxr/rexgradient"
BRAX="--data-manifest $SHARED/data-manifests/brax-v1 --labels chexpert14 --dataset brax /opt/gpudata/cxr/brax"
for m in mcr-v2 brax-v1; do
  [ -d $SHARED/data-manifests/$m ] || { echo "$m isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
done

p=$(s -N1 --ntasks-per-node=4 --gres=gpu:4 -- slurm/trainer.sh --pipeline-stage project-prototypes-supervised $MCR \
  --pretrained-weights $SUPPROTO_MCR)
ids="project $p"
dep=":$p"
runs="$SHARED/runs/$p"
for n in full 4096 2048 1024 512 256; do
  subset=""
  [ $n = full ] || subset="--train-subset $n"
  a=$(s --gres=gpu:1 -- slurm/ila.sh pila-brax-$n $PROTOSSL_MCR $BRAX $subset)
  b=$(s -d afterok:$p --gres=gpu:1 -- slurm/ila.sh rila-brax-$n \
    $SHARED/runs/$p/project-prototypes-supervised/protossl_export.pth $BRAX $subset)
  ids+=" $n $a $b"
  dep+=":$a:$b"
  runs+=" $SHARED/runs/$a $SHARED/runs/$b"
done
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $runs)
echo "$ids verify $v"
