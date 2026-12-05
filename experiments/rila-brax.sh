#!/usr/bin/env bash
# rila on BRAX: as pila-brax.sh, from SupProto MCR's projected bank (supproto-mcr-projection.sh's export; every
# prototype is eligible for assignment, and its upstream label is ignored). One 1-GPU slurm/ila.sh chain per training
# set: the full train split and the nested data subsets 8192 ... 256. Outputs:
# protossl-rad-shared/runs/<job-id>/rila-brax-<n>/.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
EXPORT=  # supproto-mcr-projection.sh's protossl-rad-shared/runs/<job-id>/project-prototypes-supervised/protossl_export.pth
EXPORT_SHA256=
[[ -n $EXPORT && -n $EXPORT_SHA256 ]] || { echo "pin SupProto MCR's projected export first (EXPORT, EXPORT_SHA256)" >&2; exit 1; }
MANIFEST=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/brax-v1
MANIFEST_SHA256=  # its provenance.json sha256, from experiments/build-data-manifests.sh's build log
[[ -n $MANIFEST_SHA256 ]] || { echo "pin brax-v1 first (MANIFEST_SHA256)" >&2; exit 1; }
DATA="--data-manifest $MANIFEST --data-manifest-sha256 $MANIFEST_SHA256 --labels chexpert14
  --dataset brax /opt/gpudata/cxr/brax"

ids=""
for n in full 8192 4096 2048 1024 512 256; do
  subset=""
  [ $n = full ] || subset="--train-subset $n"
  j=$(s --gres=gpu:1 -- slurm/ila.sh rila-brax-$n $EXPORT $EXPORT_SHA256 $DATA $subset)
  ids+=" $n $j"
done
echo "$ids"
