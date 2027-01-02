#!/usr/bin/env bash
# The node-local image cache (~/.cache/protossl-rad) of covid-19-ny-sbu-v1 on every node. Per node, one job caches the
# images not cached yet from the node's own copy of the dataset, then one checks every image is cached and a sample
# equals a fresh preprocess. The dataset has to be copied to the nodes first, by hand: equal digests in the check logs
# (over every cached file's path and size) mean that the nodes' copies agree. The other downstream manifests of its
# round (vindr-v5, padchest-v5, chexchonet-v2, midrc-sccm-virus-v2) have only images of their predecessors, which are
# cached.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
MANIFEST=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/covid-19-ny-sbu-v1
[ -d $MANIFEST ] || { echo "$MANIFEST isn't built, run experiments/data-manifests.sh first" >&2; exit 1; }

ids=""
for node in kg35-nvl01 kg35-nvl02 kg35-nvl03 kg35-nvl04; do
  data="--data-manifest $MANIFEST --dataset covid-19-ny-sbu /opt/gpudata/cxr/covid-19-ny-sbu"
  b=$(s -w $node --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.cache_cxr_images $data)
  c=$(s -d afterok:$b -w $node --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.check_cxr_cache $data)
  ids+=" $node $b $c"
done
echo "${ids# }"
