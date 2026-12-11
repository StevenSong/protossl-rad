#!/usr/bin/env bash
# Frozen transfer and ProtoSSL's fine-tuned (-ft) transfer of both pretrained banks to every downstream label set
# (BRAX chexpert14, google-four-findings, vindr-overlap / -non-overlap, padchest-overlap / -non-overlap), seed 0, full
# train split, val and test whole: one 1-GPU slurm/ila.sh --fine-tune job per arm and label set, in
# runs/seed0/<label set>/. protossl-mcr-pila from ProtoSSL MCR's export (dinov2-protossl's learn-prototypes stage, its
# latest run under protossl-dino-shared/runs/), supproto-mcr-rila from SupProto MCR's projected bank
# (experiments/supproto-mcr.sh's latest projection): learn-prototype-assignments (14 per label) ->
# project-prototypes-supervised -> compute-embeddings -> linear-probe, then <arm>-ft from the assigned export:
# learn-prototypes-supervised (backbone and bank fine-tuned with SupProto's losses, ProtoViT's joint lrs, ProtoSSL's
# plateau lr and early stopping on val_loss) -> the same three. Every stage is a stage run, skipped if its latest
# run has the same options, inputs and code. Last, verify_runs checks every latest output against the inputs it
# recorded. Needs the manifests (experiments/data-manifests.sh), ProtoSSL MCR's export and SupProto MCR's projection.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
DINO_SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
PROTOSSL_MCR=$DINO_SHARED/runs/seed$SEED/pretrain/protossl-mcr/learn-prototypes/latest/protossl_export.pth
SUPPROTO_MCR=$SHARED/runs/seed$SEED/pretrain/supproto-mcr/project-prototypes-supervised/latest/protossl_export.pth
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe"
FT_STAGES="learn-prototypes-supervised project-prototypes-supervised compute-embeddings linear-probe"
# label set, its manifest, the manifest's dataset and its root
LABEL_SETS="chexpert14 brax-v1 brax /opt/gpudata/cxr/brax
google-four-findings google-four-findings-v1 chestx-ray14 /opt/gpudata/cxr/chestx-ray14
vindr-overlap vindr-v1 vindr-cxr /opt/gpudata/cxr/vindr-cxr
vindr-non-overlap vindr-v1 vindr-cxr /opt/gpudata/cxr/vindr-cxr
padchest-overlap padchest-v1 padchest /opt/gpudata/cxr/padchest
padchest-non-overlap padchest-v1 padchest /opt/gpudata/cxr/padchest"
[ -f $PROTOSSL_MCR ] || { echo "no ProtoSSL MCR export: dinov2-protossl's learn-prototypes hasn't run" >&2; exit 1; }
[ -f $SUPPROTO_MCR ] || { echo "no SupProto MCR projection: run experiments/supproto-mcr.sh first" >&2; exit 1; }
while read -r labels manifest dataset root; do
  [ -d $SHARED/data-manifests/$manifest ] ||
    { echo "$manifest isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
done <<<"$LABEL_SETS"

ids="" dep="" latest=""
while read -r labels manifest dataset root; do
  # BRAX's run dirs are named for the dataset, as experiments/brax-transfer.sh's
  runs=$labels
  [ $labels = chexpert14 ] && runs=brax
  data="--data-manifest $SHARED/data-manifests/$manifest --labels $labels --dataset $dataset $root"
  a=$(s --gres=gpu:1 -- slurm/ila.sh --fine-tune $runs/protossl-mcr-pila $SEED $PROTOSSL_MCR $data)
  b=$(s --gres=gpu:1 -- slurm/ila.sh --fine-tune $runs/supproto-mcr-rila $SEED $SUPPROTO_MCR $data)
  ids+=" $runs $a $b"
  dep+=":$a:$b"
  for exp in protossl-mcr-pila supproto-mcr-rila; do
    for stage in $STAGES; do latest+=" $SHARED/runs/seed$SEED/$runs/$exp/$stage/latest"; done
    for stage in $FT_STAGES; do latest+=" $SHARED/runs/seed$SEED/$runs/$exp-ft/$stage/latest"; done
  done
done <<<"$LABEL_SETS"
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest)
echo "${ids# } verify $v"
