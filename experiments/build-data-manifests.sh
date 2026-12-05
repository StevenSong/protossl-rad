#!/usr/bin/env bash
# The data manifests the next runs pin, each built at this commit and then checked by a verify job: mcr-v2 (recipe
# pretrain: CheXpert+, MIMIC-CXR and ReXGradient with LaB-RAG's CheXbert report labels) and brax-v1 (recipe brax).
# mcr-v2 builds and verifies on kg35-nvl03, which has CheXpert+'s and ReXGradient's parsed metadata cached. Each build
# log ends with its provenance.json sha256, the pin the other experiments set. A build refuses to overwrite an
# existing manifest, so submit this once.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
M="python -m protossl_rad.tools.build_data_manifest"
OUT=/shared/gpudata/songs1/protossl-rad-shared/data-manifests
LABELS=/shared/gpudata/songs1/labrag-shared/labels
PRETRAIN="--dataset chexpertplus /opt/gpudata/cxr/chexpertplus --dataset mimic-cxr /opt/gpudata/cxr/mimic-cxr
  --dataset rexgradient /opt/gpudata/cxr/rexgradient"
BRAX="--dataset brax /opt/gpudata/cxr/brax"

b=$(s -w kg35-nvl03 --cpus-per-task=16 --mem=64G -- $M build --recipe pretrain --out $OUT/mcr-v2 $PRETRAIN \
  --report-labels chexpertplus $LABELS/chexpertplus --report-labels mimic-cxr $LABELS/mimic \
  --report-labels rexgradient $LABELS/rexgradient)
v=$(s -d afterok:$b -w kg35-nvl03 --cpus-per-task=16 --mem=64G -- $M verify $OUT/mcr-v2 $PRETRAIN)
ids="mcr-v2 $b $v"
b=$(s --cpus-per-task=16 --mem=64G -- $M build --recipe brax --out $OUT/brax-v1 $BRAX)
v=$(s -d afterok:$b --cpus-per-task=16 --mem=64G -- $M verify $OUT/brax-v1 $BRAX)
ids+=" brax-v1 $b $v"
echo "$ids"
