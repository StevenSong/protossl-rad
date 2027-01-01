#!/usr/bin/env bash
# The node-local image cache (~/.cache/protossl-rad) of the semantically non-overlapping downstream pair,
# chexchonet-v1 and midrc-sccm-virus-v1, on every node. Per node and manifest, one job caches the images not cached yet
# from the node's own copy of the dataset, then one checks every image is cached and a sample equals a fresh
# preprocess. The datasets were copied to the nodes by hand, so no node copies another's cache: equal digests in the
# check logs (per dataset, over every cached file's path and size) mean that the nodes' copies of the data agree too.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
MANIFESTS=/shared/gpudata/songs1/protossl-rad-shared/data-manifests
CXR=/opt/gpudata/cxr
NAMES="chexchonet midrc-sccm-virus"
for name in $NAMES; do
  [ -d $MANIFESTS/$name-v1 ] || { echo "$name-v1 isn't built, run experiments/data-manifests.sh first" >&2; exit 1; }
done

ids=""
for node in kg35-nvl01 kg35-nvl02 kg35-nvl03 kg35-nvl04; do
  ids+=" $node"
  for name in $NAMES; do
    data="--data-manifest $MANIFESTS/$name-v1 --dataset $name $CXR/$name"
    b=$(s -w $node --cpus-per-task=32 --mem=64G -- python -m protossl_rad.tools.cache_cxr_images $data)
    c=$(s -d afterok:$b -w $node --cpus-per-task=32 --mem=64G -- python -m protossl_rad.tools.check_cxr_cache $data)
    ids+=" $b $c"
  done
done
echo "${ids# }"
