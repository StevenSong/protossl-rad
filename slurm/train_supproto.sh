#!/usr/bin/env bash
# SupProto pretraining (protossl_rad.tools.train_supproto), one srun task per GPU on one node. Run it through
# slurm/submit.sh; 1 whole node, 4 GPUs x 80 = ProtoSSL MCR's global batch of 320:
#
#   slurm/submit.sh -N1 --ntasks-per-node=4 --gres=gpu:4 -- slurm/train_supproto.sh \
#     --label-set <label set dir> --label-set-sha256 <its images.csv sha256> \
#     --dataset chexpertplus <root> --dataset mimic-cxr <root> --dataset rexgradient <root> \
#     --pretrained <dinov2_vitb14_pretrain.pth> --pretrained-sha256 <sha256> [other train_supproto options]
#
# One node only: the multi-node rail setup (one-rail GRES + NCCL_IB_HCA, or device reversal on whole nodes) of
# dinov2-protossl's slurm/train.sh isn't ported, and ProtoSSL MCR ran on one node. --output-dir is set here: node-local
# ~/protossl-rad-run/train/<job-id>/. When the job ends, the metrics, both exports and the push provenance (and on a
# collective timeout, every rank's NCCL flight recorder dump; the Python stacks are in the job log) are published to PROTOSSL_RAD_SHARED_ROOT/train/<job-id>/,
# as far as they exist. If training stalls, slurm/dump_on_stall.sh prints every rank's native stacks to the job log.
set -euo pipefail

[[ -n ${SLURM_JOB_ID:-} && -n ${PROTOSSL_RAD_COMMIT:-} ]] ||
  { echo "run through slurm/submit.sh (needs a Slurm job and slurm/job.sh's env)" >&2; exit 1; }
(($#)) || { echo "usage: slurm/train_supproto.sh <train_supproto options, without --output-dir>" >&2; exit 1; }

root=${PROTOSSL_RAD_RUN_ROOT:-$HOME/protossl-rad-run}
shared=${PROTOSSL_RAD_SHARED_ROOT:-/shared/gpudata/songs1/protossl-rad-shared}
out=$root/train/$SLURM_JOB_ID

((SLURM_JOB_NUM_NODES == 1)) || { echo "one node only (see the top of this script)" >&2; exit 1; }
[[ $SLURM_TASKS_PER_NODE =~ ^[0-9]+$ ]] || { echo "unexpected SLURM_TASKS_PER_NODE $SLURM_TASKS_PER_NODE" >&2; exit 1; }
((SLURM_TASKS_PER_NODE == ${SLURM_GPUS_ON_NODE:-0})) ||
  { echo "need one task per GPU: $SLURM_TASKS_PER_NODE tasks, ${SLURM_GPUS_ON_NODE:-0} GPUs" >&2; exit 1; }
# A hung collective tears the process down after the NCCL timeout, and srun then the job, instead of holding the GPUs.
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# One torch thread per physical core of the task's CPU share.
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2)) OPENBLAS_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2))
# CUDA device indices = nvidia-smi indices = Slurm's CUDA_VISIBLE_DEVICES (PCI bus order).
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Blocking NCCL communicators, also should init_process_group get a device_id again (train_supproto passes none): with
# one, torch 2.7 makes them nonblocking, and then a collective's launching thread and the NCCL watchdog both complete
# the comm's NCCL group job (ncclCommGetAsyncError, not synchronized in NCCL 2.30.7 or 2.32.7); the watchdog can end up
# joining a finished job's thread forever while it holds the lock the next collective needs, which hangs the whole job.
export TORCH_NCCL_USE_COMM_NONBLOCKING=0
# NCCL flight recorder: on a collective timeout every rank dumps its recent collectives, the only record of which
# collective each rank was in. outside the output dir, which train_supproto requires to be empty
traces=$out.nccl-traces
export TORCH_NCCL_TRACE_BUFFER_SIZE=${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000} TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE=$traces/rank_  # torch 2.7's name (TORCH_FR_DUMP_TEMP_FILE later)
# The watchdog then aborts the process; this prints every thread's Python stack to the log first, i.e. where a rank
# that stopped issuing collectives is blocked
export PYTHONFAULTHANDLER=1
# Each rank's PID, for slurm/dump_on_stall.sh. outside the output dir too
pids=$out.pids
mkdir -p "$out" "$traces" "$pids"
echo "$SLURM_NTASKS GPUs, output_dir $out"

dest=$shared/train/$SLURM_JOB_ID
publish() { # src, name: one copy, visible only once complete
  mkdir -p "$dest"
  cp "$1" "$dest/.$2.tmp"
  mv "$dest/.$2.tmp" "$dest/$2"
  echo "published $dest/$2"
}
watcher=''
# Also when training fails: the metrics so far and any NCCL traces.
publish_outputs() {
  local rc=$? f
  [[ -n $watcher ]] && kill "$watcher" 2>/dev/null || true
  for f in metrics.jsonl push.pt protossl_export_prepush.pth protossl_export_push.pth; do
    [[ -e $out/$f ]] && publish "$out/$f" "$f"
  done
  for f in "$traces"/*; do
    [[ -e $f ]] && publish "$f" "nccl-traces.${f##*/}"
  done
  exit "$rc"
}
trap publish_outputs EXIT

# Runs as each srun task: the GPU SLURM_LOCALID among the node's visible GPUs (train_supproto picks the same one),
# the task pinned to that GPU's socket.
train_task() {
  local out=$1 pids=$2
  shift 2
  local gpus idx bus first pkg cpus
  IFS=, read -ra gpus <<<"$CUDA_VISIBLE_DEVICES"
  idx=${gpus[$SLURM_LOCALID]}
  bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$idx") # 00000000:1B:00.0
  bus=${bus,,}
  bus=${bus#0000} # sysfs has a 4-digit domain
  first=$(cut -d, -f1 "/sys/bus/pci/devices/$bus/local_cpulist" | cut -d- -f1)
  pkg=$(cat "/sys/devices/system/cpu/cpu$first/topology/physical_package_id")
  cpus=$(grep -lx "$pkg" /sys/devices/system/cpu/cpu[0-9]*/topology/physical_package_id |
    sed -E 's|.*/cpu([0-9]+)/.*|\1|' | sort -n | paste -sd,)
  echo "$(hostname) rank $SLURM_PROCID: GPU $idx ($bus), socket $pkg, pid $$"
  echo $$ >"$pids/$SLURM_PROCID" # exec keeps the PID
  exec taskset -c "$cpus" python -m protossl_rad.tools.train_supproto --output-dir "$out" --allow-ptrace "$@"
}

# Stall = no metrics for 5 min: a healthy run logs every few seconds (the full push may trip it once, a harmless
# dump), and its 3 dumps then land before the NCCL watchdog's 10 min timeout aborts the hung ranks.
"$(dirname "${BASH_SOURCE[0]}")/dump_on_stall.sh" "$out/metrics.jsonl" "$pids" 300 &
watcher=$!

srun --kill-on-bad-exit=1 --cpu-bind=none \
  bash -c "set -euo pipefail; $(declare -f train_task); train_task $(printf '%q ' "$out" "$pids" "$@")"
