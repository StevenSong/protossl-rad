#!/usr/bin/env bash
# ProtoSSL MCR PCLR (the prototype head trained with SimCLR on bank activations) on every downstream label set and
# training set size, seed 0, next to experiments/mcr-transfer.sh's protossl-mcr-pila and supproto-mcr-rila: frozen
# transfer and ProtoSSL's fine-tuned (-ft) transfer, one 1-GPU slurm/ila.sh --fine-tune job per label set and training
# set, all on kg35-nvl03's rail-1 GPUs (2 jobs at a time).
# protossl-mcr-pclr-pila from ProtoSSL MCR PCLR's export (dinov2-protossl's learn-prototypes stage, its latest run
# under protossl-dino-shared/runs/seed0/pretrain/protossl-mcr-pclr/): learn-prototype-assignments (14 per label) ->
# project-prototypes-supervised -> compute-embeddings -> linear-probe, then protossl-mcr-pclr-pila-ft from the assigned
# export: learn-prototypes-supervised (backbone and bank fine-tuned with SupProto's losses, ProtoViT's joint lrs and
# stochastic depth 0.1, ProtoSSL's plateau lr and early stopping on val_loss) -> the same three. Label sets and
# training sets as experiments/mcr-transfer.sh's: BRAX chexpert14, google-four-findings, vindr-overlap /
# -non-overlap, padchest-overlap / -non-overlap, each on the full train split (runs/seed0/<label set>/) and ProtoSSL's
# nested subsets (runs/seed0/<label set>-<n>/); val and test whole in every job. Every stage is a stage run, skipped if
# its latest run has the same options, inputs and code. Last, verify_runs checks every latest output against the
# inputs it recorded. Needs the manifests (experiments/data-manifests.sh) and ProtoSSL MCR PCLR's export.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
DINO_SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
# kg35-nvl03's rail-1 pair (GPUs 2-3, socket 1), one GPU per job
GPU="-w kg35-nvl03 --gres=gpu:h200_rail1:1"
PCLR=$DINO_SHARED/runs/seed$SEED/pretrain/protossl-mcr-pclr/learn-prototypes/latest/protossl_export.pth
EXP=protossl-mcr-pclr-pila
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe"
FT_STAGES="learn-prototypes-supervised project-prototypes-supervised compute-embeddings linear-probe"
# run dir name, label set, its manifest, the manifest's dataset, its root, the training subsets
LABEL_SETS="brax chexpert14 brax-v1 brax /opt/gpudata/cxr/brax 4096,2048,1024,512,256
google-four-findings google-four-findings google-four-findings-v2 chestx-ray14 /opt/gpudata/cxr/chestx-ray14 1024,512,256
vindr-overlap vindr-overlap vindr-v2 vindr-cxr /opt/gpudata/cxr/vindr-cxr 8192,4096,2048,1024,512,256
vindr-non-overlap vindr-non-overlap vindr-v2 vindr-cxr /opt/gpudata/cxr/vindr-cxr 8192,4096,2048,1024,512,256
padchest-overlap padchest-overlap padchest-v2 padchest /opt/gpudata/cxr/padchest 8192,4096,2048,1024,512,256
padchest-non-overlap padchest-non-overlap padchest-v2 padchest /opt/gpudata/cxr/padchest 8192,4096,2048,1024,512,256"
[ -f $PCLR ] || { echo "no ProtoSSL MCR PCLR export: dinov2-protossl's learn-prototypes hasn't run" >&2; exit 1; }
while read -r name labels manifest dataset root subsets; do
  [ -d $SHARED/data-manifests/$manifest ] ||
    { echo "$manifest isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
done <<<"$LABEL_SETS"

ids="" dep="" latest=""
while read -r name labels manifest dataset root subsets; do
  data="--data-manifest $SHARED/data-manifests/$manifest --labels $labels --dataset $dataset $root"
  for n in full ${subsets//,/ }; do
    runs=$name subset=""
    [ $n = full ] || { runs=$name-$n; subset="--train-subset $n"; }
    a=$(s $GPU -- slurm/ila.sh --fine-tune $runs/$EXP $SEED $PCLR $data $subset)
    ids+=" $runs $a"
    dep+=":$a"
    for stage in $STAGES; do latest+=" $SHARED/runs/seed$SEED/$runs/$EXP/$stage/latest"; done
    for stage in $FT_STAGES; do latest+=" $SHARED/runs/seed$SEED/$runs/$EXP-ft/$stage/latest"; done
  done
done <<<"$LABEL_SETS"
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest)
echo "${ids# } verify $v"
