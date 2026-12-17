#!/usr/bin/env bash
# The node-local image cache (~/.cache/protossl-rad, shared with dinov2-protossl) of the MCRNB data manifest mcrnb-v1
# on every node: pretraining reads cached images and doesn't build them. MCRNB adds to mcrn-v1's cache the laterals and
# untagged views of CheXpert+, MIMIC-CXR and ReXGradient (every split) and all of BRAX. As for mcrn-v1's NIH images,
# one node builds and the others copy: on kg35-nvl01 one job caches every mcrnb-v1 image not cached yet (cached ones
# are skipped) and one checks every mcrnb-v1 image is cached and a sample equals a fresh preprocess; then on each other
# node one job pulls nvl01's cache of the five datasets (slurm/copy-image-cache.sh, missing files only) and one checks
# it the same way. Equal digests in the check logs mean equal copies across nodes.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
MANIFEST=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcrnb-v1
CXR=/opt/gpudata/cxr
NAMES="chexpertplus mimic-cxr rexgradient chestx-ray14 brax"
ALL=""
for name in $NAMES; do ALL+=" --dataset $name $CXR/$name"; done
SRC=kg35-nvl01
[ -d $MANIFEST ] || { echo "$MANIFEST isn't built, run experiments/data-manifests.sh first" >&2; exit 1; }

check() { # node, dependency
  s -d afterok:$2 -w $1 --cpus-per-task=32 --mem=64G -- \
    python -m protossl_rad.tools.check_cxr_cache --data-manifest $MANIFEST $ALL
}
b=$(s -w $SRC --cpus-per-task=32 --mem=64G -- \
  python -m protossl_rad.tools.cache_cxr_images --data-manifest $MANIFEST $ALL)
c=$(check $SRC $b)
ids="$SRC $b $c"
for node in kg35-nvl02 kg35-nvl03 kg35-nvl04; do
  r=$(s -d afterok:$c -w $node --cpus-per-task=8 --mem=16G -- slurm/copy-image-cache.sh $SRC $NAMES)
  ids+=" $node $r $(check $node $r)"
done
echo "$ids"
