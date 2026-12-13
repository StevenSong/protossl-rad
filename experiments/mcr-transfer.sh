#!/usr/bin/env bash
# ProtoSSL MCR, its PCLR variant and SupProto MCR on every downstream label set and training set size, seed 0: frozen
# transfer and ProtoSSL's fine-tuned (-ft) transfer, one 1-GPU slurm/ila.sh --fine-tune job per arm, label set and
# training set, all on kg35-nvl03's rail-1 GPUs (2 jobs at a time).
#
#   experiments/mcr-transfer.sh [arm ...]   (default: every arm)
#
# protossl-mcr-pila from ProtoSSL MCR's export, protossl-mcr-pclr-pila from ProtoSSL MCR PCLR's (the prototype head
# trained with SimCLR on bank activations; both dinov2-protossl's learn-prototypes stage, its latest run under
# protossl-dino-shared/runs/pretrain/<experiment>/), supproto-mcr-rila from SupProto MCR's projected bank
# (experiments/supproto-mcr.sh's latest projection): learn-prototype-assignments (14 per label) ->
# project-prototypes-supervised -> compute-embeddings -> linear-probe, then <arm>-ft from the assigned export:
# learn-prototypes-supervised (backbone and bank fine-tuned with SupProto's losses, ProtoViT's joint lrs and stochastic
# depth 0.1, ProtoSSL's plateau lr and early stopping on val_loss) -> the same three. Label sets: BRAX chexpert14,
# google-four-findings, vindr-overlap / -non-overlap, padchest-overlap / -non-overlap. Training sets: the full train
# split (runs/seed0/<label set>/) and ProtoSSL's nested subsets (runs/seed0/<label set>-<n>/), powers of 2 from 256,
# without one next to the full split on a log-2 axis (BRAX's 8192 and Google's 2048); val and test whole in every job.
# BRAX's run dirs are named for the dataset (brax, brax-<n>), as experiments/brax-transfer.sh's. Every stage is a stage
# run, skipped if its latest run has the same options, inputs and code. Last, verify_runs checks every latest output of
# the submitted arms against the inputs it recorded. Needs the manifests (experiments/data-manifests.sh) and the
# submitted arms' exports.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
DINO_SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
# kg35-nvl03's rail-1 pair (GPUs 2-3, socket 1), one GPU per job
GPU="-w kg35-nvl03 --gres=gpu:h200_rail1:1"
# each arm's export
declare -A EXPORTS=(
  [protossl-mcr-pila]=$DINO_SHARED/runs/seed$SEED/pretrain/protossl-mcr/learn-prototypes/latest/protossl_export.pth
  [protossl-mcr-pclr-pila]=$DINO_SHARED/runs/seed$SEED/pretrain/protossl-mcr-pclr/learn-prototypes/latest/protossl_export.pth
  [supproto-mcr-rila]=$SHARED/runs/seed$SEED/pretrain/supproto-mcr/project-prototypes-supervised/latest/protossl_export.pth
)
ARMS=${*:-protossl-mcr-pila protossl-mcr-pclr-pila supproto-mcr-rila}
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe"
FT_STAGES="learn-prototypes-supervised project-prototypes-supervised compute-embeddings linear-probe"
# run dir name, label set, its manifest, the manifest's dataset, its root, the training subsets
LABEL_SETS="brax chexpert14 brax-v1 brax /opt/gpudata/cxr/brax 4096,2048,1024,512,256
google-four-findings google-four-findings google-four-findings-v2 chestx-ray14 /opt/gpudata/cxr/chestx-ray14 1024,512,256
vindr-overlap vindr-overlap vindr-v2 vindr-cxr /opt/gpudata/cxr/vindr-cxr 8192,4096,2048,1024,512,256
vindr-non-overlap vindr-non-overlap vindr-v2 vindr-cxr /opt/gpudata/cxr/vindr-cxr 8192,4096,2048,1024,512,256
padchest-overlap padchest-overlap padchest-v2 padchest /opt/gpudata/cxr/padchest 8192,4096,2048,1024,512,256
padchest-non-overlap padchest-non-overlap padchest-v2 padchest /opt/gpudata/cxr/padchest 8192,4096,2048,1024,512,256"
for exp in $ARMS; do
  [ -n "${EXPORTS[$exp]:-}" ] || { echo "unknown arm $exp (arms: ${!EXPORTS[*]})" >&2; exit 1; }
  [ -f ${EXPORTS[$exp]} ] || { echo "no $exp export ${EXPORTS[$exp]}" >&2; exit 1; }
done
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
    ids+=" $runs"
    for exp in $ARMS; do
      j=$(s $GPU -- slurm/ila.sh --fine-tune $runs/$exp $SEED ${EXPORTS[$exp]} $data $subset)
      ids+=" $j"
      dep+=":$j"
      for stage in $STAGES; do latest+=" $SHARED/runs/seed$SEED/$runs/$exp/$stage/latest"; done
      for stage in $FT_STAGES; do latest+=" $SHARED/runs/seed$SEED/$runs/$exp-ft/$stage/latest"; done
    done
  done
done <<<"$LABEL_SETS"
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest)
echo "${ids# } verify $v"
