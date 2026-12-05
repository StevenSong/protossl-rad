#!/usr/bin/env bash
# pila on BRAX: ProtoSSL MCR's bank (protossl-dino train/31391, final export) transferred frozen to BRAX (manifest
# brax-v1, label set chexpert14). Each job is one 1-GPU slurm/ila.sh chain: learn-prototype-assignments (14 per
# label) -> project-prototypes-supervised -> compute-embeddings -> linear probe. There is one job per training set:
# the full train split and ProtoSSL's nested data subsets 8192 ... 256. Val and test are whole in every job. Outputs:
# protossl-rad-shared/runs/<job-id>/pila-brax-<n>/. Check the projection record's source_reproduced (the tie tolerance
# under bf16).
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
EXPORT=/shared/gpudata/songs1/protossl-dino-shared/train/31391/protossl_export_training_78399.pth
EXPORT_SHA256=f40d246331c8a4071a93c7f0195eba5be405f1cb007de2fade9b9d189d582151
MANIFEST=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/brax-v1
MANIFEST_SHA256=  # its provenance.json sha256, from experiments/build-data-manifests.sh's build log
[[ -n $MANIFEST_SHA256 ]] || { echo "pin brax-v1 first (MANIFEST_SHA256)" >&2; exit 1; }
DATA="--data-manifest $MANIFEST --data-manifest-sha256 $MANIFEST_SHA256 --labels chexpert14
  --dataset brax /opt/gpudata/cxr/brax"

ids=""
for n in full 8192 4096 2048 1024 512 256; do
  subset=""
  [ $n = full ] || subset="--train-subset $n"
  j=$(s --gres=gpu:1 -- slurm/ila.sh pila-brax-$n $EXPORT $EXPORT_SHA256 $DATA $subset)
  ids+=" $n $j"
done
echo "$ids"
