#!/usr/bin/env bash
# Pull another node's image cache of the given datasets into this node's (run as a job on the receiving node):
#
#   slurm/copy-image-cache.sh <source node> <dataset>...
#
# Per dataset, rsync over ssh from the same cache root on the source node (same user, same PROTOSSL_RAD_CACHE_DIR or
# ~/.cache/protossl-rad). Only files missing here are copied (--ignore-existing): a cached image is a deterministic
# preprocess of its source, so one already here is the same image. Build locks, temp files and the completeness markers
# (_complete_*) aren't copied, so a partial copy can't pass for complete; check_cxr_cache checks the result, and a
# run's first load writes the markers again.
set -euo pipefail
(($# >= 2)) || { echo "usage: slurm/copy-image-cache.sh <source node> <dataset>..." >&2; exit 1; }
src=$1
shift
lookup="import sys; from protossl_rad.datasets._image_cache import get_cache_root; print(get_cache_root(sys.argv[1]))"
for name in "$@"; do
  root=$(python -c "$lookup" "$name")
  mkdir -p "$root"
  echo "$name: $src:$root/ -> $(hostname):$root/"
  rsync -a --ignore-existing --stats --exclude=.build.lock --exclude='_complete_*' --exclude='*.tmp.png' \
    "$src:$root/" "$root/"
done
