#!/usr/bin/env bash
# How NCCL lays out communication on one node, for each given NCCL version: the node count NCCL reports
# (nNodes / localRanks; NCCL 2.30.7 counts each NVLink pair of a kg35 node as its own node, NVIDIA/nccl#2345) and the
# transport of every hop, from slurm/nccl_probe.py (#2345's all-reduce probe) on all of the job's GPUs.
#
#   slurm/submit.sh --gres=gpu:4 --cpus-per-task=32 [-w <node>] -- slurm/nccl_probe.sh <nccl-version>...
#   e.g. ... -- slurm/nccl_probe.sh 2.30.7 2.32.7
#
# Each version gets its own env under ~/protossl-rad-run/nccl-envs/<version>/: this commit's torch with
# nvidia-nccl-cu12 overridden to that version (as pyproject.toml pins it). NCCL env vars set when submitting reach
# the probe (sbatch exports the environment). The summary is in the job log; every rank's NCCL INFO log is published
# to PROTOSSL_RAD_SHARED_ROOT/nccl-probe/<job-id>.tar.gz. Without Slurm, runs on the local host's visible GPUs.
set -euo pipefail

(($#)) || { echo "usage: slurm/nccl_probe.sh <nccl-version>..." >&2; exit 1; }
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=${PROTOSSL_RAD_RUN_ROOT:-$HOME/protossl-rad-run}
shared=${PROTOSSL_RAD_SHARED_ROOT:-/shared/gpudata/songs1/protossl-rad-shared}
id=${SLURM_JOB_ID:-local-$$}
out=$root/nccl-probe/$id
mkdir -p "$out"

if [[ -n ${SLURM_JOB_ID:-} ]]; then
  ((SLURM_JOB_NUM_NODES == 1)) || { echo "one node only" >&2; exit 1; }
  publish() {
    local rc=$?
    mkdir -p "$shared/nccl-probe"
    tar -czf "$shared/nccl-probe/.$id.tar.gz.tmp" -C "$root/nccl-probe" "$id" &&
      mv "$shared/nccl-probe/.$id.tar.gz.tmp" "$shared/nccl-probe/$id.tar.gz" &&
      echo "published $shared/nccl-probe/$id.tar.gz"
    exit "$rc"
  }
  trap publish EXIT
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ngpus=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES:?no GPUs visible}" | wc -l)
echo "$(hostname): $ngpus GPUs ($CUDA_VISIBLE_DEVICES), driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i 0)"
nvidia-smi topo -m
env | grep -E '^NCCL_' | sort | sed 's/^/set: /' || true

# The torch build of this commit's env (job.sh activates it), so only NCCL differs from training.
torch=$(python -c 'import torch; print(torch.__version__)') # e.g. 2.7.0+cu128
index=https://download.pytorch.org/whl/${torch#*+}
uv=$(UV_INSTALL_DIR=$root/bin "$here/../envs/install-uv.sh")
export UV_CACHE_DIR=$root/uv-cache UV_PYTHON_INSTALL_DIR=$root/python

for v in "$@"; do
  [[ $v =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "not an NCCL version: $v" >&2; exit 1; }
  env=$root/nccl-envs/$v
  (
    # Built once per node and version; the lock keeps concurrent jobs from building the same env.
    mkdir -p "$root/nccl-envs"
    exec 9>"$root/nccl-envs/.lock"
    flock 9
    if [[ ! -e $env/.ready ]]; then
      echo "building $env"
      rm -rf "$env" # left half-built by a crashed build
      # --no-config: this checkout's [tool.uv] settings (its own NCCL override) would apply too
      "$uv" venv -q --no-config --python "$(python -c 'import sys; print(sys.executable)')" "$env"
      echo "nvidia-nccl-cu12==$v" >"$env/override.txt"
      # numpy for all_gather_object
      "$uv" pip install -q --no-config --python "$env/bin/python" "torch==$torch" numpy --index-url "$index" \
        --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match --override "$env/override.txt"
      touch "$env/.ready"
    fi
  )

  d=$out/$v
  mkdir -p "$d"
  echo "=== NCCL $v"
  rc=0
  # A hang shows as the timeout's exit 124 instead of holding the GPUs.
  NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,ENV,GRAPH,NET} NCCL_DEBUG_FILE=$d/nccl.%h.%p.log \
    timeout 300 "$env/bin/torchrun" --standalone --nproc_per_node="$ngpus" "$here/nccl_probe.py" \
    >"$d/stdout.log" 2>&1 || rc=$?
  echo "exit $rc"
  grep -h "^rank [0-9]*: NCCL" "$d/stdout.log" || tail -20 "$d/stdout.log"
  grep -ho "nRanks [0-9]* nNodes [0-9]* localRanks [0-9]*" "$d"/nccl.*.log | sort | uniq -c || true
  # "Channel 00/0 : 0[0] -> 1[1] via P2P/CUMEM", "Channel 01 : 0[0] -> 3[3] via SHM/direct/direct", NET with [send]
  grep -hoE "Channel [0-9]+(/[0-9]+)? : [0-9]+\[[0-9]+\] -> [0-9]+\[[0-9]+\] (\[[a-z]+\] )?via [^ ]+" "$d"/nccl.*.log |
    sed -E 's|Channel [0-9]+(/[0-9]+)? : ||' | sort | uniq -c || true
done
