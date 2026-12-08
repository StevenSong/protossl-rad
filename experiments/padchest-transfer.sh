#!/usr/bin/env bash
# Frozen transfer of both pretrained banks to PadChest's physician-labelled images (manifest padchest-v1): label sets
# padchest-overlap (terms the pretraining labels cover) and padchest-non-overlap (terms they don't), ProtoSSL's ila
# experiments at seed 0:
# protossl-mcr-pila from ProtoSSL MCR's export (dinov2-protossl's learn-prototypes stage, its latest run under
# protossl-dino-shared/runs/), supproto-mcr-rila from SupProto MCR's projected bank (experiments/supproto-mcr.sh's
# latest projection), each one 1-GPU slurm/ila.sh job per label set on the full train split, val and test whole
# (learn-prototype-assignments, 14 per label -> project-prototypes-supervised -> compute-embeddings -> linear-probe,
# each a stage run, skipped if its latest run has the same options, inputs and code), in runs/seed0/<label set>/.
# Last, verify_runs checks every latest output against the inputs it recorded. Needs the manifest
# (experiments/data-manifests.sh), ProtoSSL MCR's export and SupProto MCR's projection.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
DINO_SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
PROTOSSL_MCR=$DINO_SHARED/runs/seed$SEED/pretrain/protossl-mcr/learn-prototypes/latest/protossl_export.pth
SUPPROTO_MCR=$SHARED/runs/seed$SEED/pretrain/supproto-mcr/project-prototypes-supervised/latest/protossl_export.pth
MANIFEST=$SHARED/data-manifests/padchest-v1
DATA="--data-manifest $MANIFEST --dataset padchest /opt/gpudata/cxr/padchest"
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe"
[ -d $MANIFEST ] || { echo "$MANIFEST isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
[ -f $PROTOSSL_MCR ] || { echo "no ProtoSSL MCR export: dinov2-protossl's learn-prototypes hasn't run" >&2; exit 1; }
[ -f $SUPPROTO_MCR ] || { echo "no SupProto MCR projection: run experiments/supproto-mcr.sh first" >&2; exit 1; }

ids="" dep="" latest=""
for labels in padchest-overlap padchest-non-overlap; do
  a=$(s --gres=gpu:1 -- slurm/ila.sh $labels/protossl-mcr-pila $SEED $PROTOSSL_MCR $DATA --labels $labels)
  b=$(s --gres=gpu:1 -- slurm/ila.sh $labels/supproto-mcr-rila $SEED $SUPPROTO_MCR $DATA --labels $labels)
  ids+=" $labels $a $b"
  dep+=":$a:$b"
  for exp in protossl-mcr-pila supproto-mcr-rila; do
    for stage in $STAGES; do latest+=" $SHARED/runs/seed$SEED/$labels/$exp/$stage/latest"; done
  done
done
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest)
echo "${ids# } verify $v"
