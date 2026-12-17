#!/usr/bin/env bash
# The node-local image cache (~/.cache/protossl-rad, shared with dinov2-protossl) of the MCRNB data manifest mcrnb-v1
# on every node: pretraining reads cached images and doesn't build them. MCRNB adds to mcrn-v1's cache the laterals and
# untagged views of CheXpert+, MIMIC-CXR and ReXGradient (every split) and all of BRAX. Per node, one job caches every
# mcrnb-v1 image not cached yet (cached ones are skipped), then one checks every mcrnb-v1 image is cached and a sample
# equals a fresh preprocess. Equal digests in the check logs mean equal copies across nodes.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
MANIFEST=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcrnb-v1
CXR=/opt/gpudata/cxr
ALL="--dataset chexpertplus $CXR/chexpertplus --dataset mimic-cxr $CXR/mimic-cxr --dataset rexgradient $CXR/rexgradient
  --dataset chestx-ray14 $CXR/chestx-ray14 --dataset brax $CXR/brax"
[ -d $MANIFEST ] || { echo "$MANIFEST isn't built, run experiments/data-manifests.sh first" >&2; exit 1; }

ids=""
for node in kg35-nvl01 kg35-nvl02 kg35-nvl03 kg35-nvl04; do
  b=$(s -w $node --cpus-per-task=32 --mem=64G -- \
    python -m protossl_rad.tools.cache_cxr_images --data-manifest $MANIFEST $ALL)
  c=$(s -d afterok:$b -w $node --cpus-per-task=32 --mem=64G -- \
    python -m protossl_rad.tools.check_cxr_cache --data-manifest $MANIFEST $ALL)
  ids+=" $node $b $c"
done
echo "${ids# }"
