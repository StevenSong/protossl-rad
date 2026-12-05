#!/usr/bin/env bash
# One stage of ProtoSSL's pipeline (protossl_rad.trainer --pipeline-stage), one srun task per GPU on one node, as a
# stage run of <dataset>/<experiment> at <seed> (protossl_rad.tools.stage_runs). Run it through slurm/submit.sh.
# learn-prototypes-supervised: 1 whole node, 4 GPUs x 80 = ProtoSSL MCR's global batch of 320:
#
#   slurm/submit.sh -N1 --ntasks-per-node=4 --gres=gpu:4 -- slurm/trainer.sh pretrain/supproto-mcr 0 \
#     --pipeline-stage learn-prototypes-supervised \
#     --data-manifest <data manifest dir> --labels chexbert14 \
#     --dataset chexpertplus <root> --dataset mimic-cxr <root> --dataset rexgradient <root> \
#     --pretrained-weights <dinov2_vitb14_pretrain.pth> [other trainer options]
#
# project-prototypes-supervised runs the same way on fewer GPUs if wanted; the other stages take 1 GPU, 1 task
# (--gres=gpu:1). One node only: the multi-node rail setup (one-rail GRES + NCCL_IB_HCA, or device reversal on whole
# nodes) of dinov2-protossl's slurm/train.sh isn't ported, and ProtoSSL MCR ran on one node. The stage's run dir is
# PROTOSSL_RAD_SHARED_ROOT/runs/seed<seed>/<dataset>/<experiment>/<stage>/: if its latest run has the same options,
# inputs and code, the job only prints SKIP. Otherwise the stage runs in node-local ~/protossl-rad-run/staging/<job-id>/
# (--output-dir, set here; <seed> is its --seed). When it ends, every file it wrote (and on a collective timeout,
# every rank's NCCL flight recorder dump; the Python stacks are in the job log) is published, read-only, to the run
# dir's v<N>-<job-id>/, and if it succeeded, latest points there.
set -euo pipefail

[[ -n ${SLURM_JOB_ID:-} && -n ${PROTOSSL_RAD_COMMIT:-} ]] ||
  { echo "run through slurm/submit.sh (needs a Slurm job and slurm/job.sh's env)" >&2; exit 1; }
usage="usage: slurm/trainer.sh <dataset>/<experiment> <seed> --pipeline-stage <stage> <trainer options, without
  --output-dir and --seed>"
(($# >= 2)) || { echo "$usage" >&2; exit 1; }
run=$1 seed=$2
shift 2
[[ $run =~ ^[a-z0-9.-]+/[a-z0-9.-]+$ ]] || { echo "bad <dataset>/<experiment> $run" >&2; exit 1; }
[[ $seed =~ ^[0-9]+$ ]] || { echo "bad seed $seed" >&2; exit 1; }
stage=
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  [[ ${args[i]} == --output-dir* || ${args[i]} == --seed* ]] && { echo "$usage" >&2; exit 1; }
  [[ ${args[i]} == --pipeline-stage ]] && stage=${args[i + 1]:-}
done
[[ $stage =~ ^[a-z-]+$ ]] || { echo "$usage" >&2; exit 1; }
args=(--seed "$seed" "${args[@]}")

root=${PROTOSSL_RAD_RUN_ROOT:-$HOME/protossl-rad-run}
shared=${PROTOSSL_RAD_SHARED_ROOT:-/shared/gpudata/songs1/protossl-rad-shared}
((SLURM_JOB_NUM_NODES == 1)) || { echo "one node only (see the top of this script)" >&2; exit 1; }
[[ $SLURM_TASKS_PER_NODE =~ ^[0-9]+$ ]] || { echo "unexpected SLURM_TASKS_PER_NODE $SLURM_TASKS_PER_NODE" >&2; exit 1; }
((SLURM_TASKS_PER_NODE == ${SLURM_GPUS_ON_NODE:-0})) ||
  { echo "need one task per GPU: $SLURM_TASKS_PER_NODE tasks, ${SLURM_GPUS_ON_NODE:-0} GPUs" >&2; exit 1; }
res=$(python -m protossl_rad.tools.stage_runs begin "$shared/runs/seed$seed/$run/$stage" protossl_rad.trainer \
  "${args[@]}")
read -r action dest <<<"$res"
if [[ $action == skip ]]; then
  echo "$stage: SKIP, $dest ran with these options, inputs and code"
  exit 0
fi
out=$root/staging/$SLURM_JOB_ID/$stage

# A hung collective tears the process down after the NCCL timeout, and srun then the job, instead of holding the GPUs.
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# One torch thread per physical core of the task's CPU share.
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2)) OPENBLAS_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2))
# CUDA device indices = nvidia-smi indices = Slurm's CUDA_VISIBLE_DEVICES (PCI bus order).
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Blocking NCCL communicators, also should init_process_group get a device_id again (the trainer passes none): with
# one, torch 2.7 makes them nonblocking, and then a collective's launching thread and the NCCL watchdog both complete
# the comm's NCCL group job (ncclCommGetAsyncError, not synchronized in NCCL 2.30.7 or 2.32.7); the watchdog can end up
# joining a finished job's thread forever while it holds the lock the next collective needs, which hangs the whole job.
export TORCH_NCCL_USE_COMM_NONBLOCKING=0
# NCCL flight recorder: on a collective timeout every rank dumps its recent collectives, the only record of which
# collective each rank was in. outside the output dir, which the trainer requires to be empty
traces=$out.nccl-traces
export TORCH_NCCL_TRACE_BUFFER_SIZE=${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000} TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE=$traces/rank_  # torch 2.7's name (TORCH_FR_DUMP_TEMP_FILE later)
# The watchdog then aborts the process; this prints every thread's Python stack to the log first, i.e. where a rank
# that stopped issuing collectives is blocked
export PYTHONFAULTHANDLER=1
mkdir -p "$out" "$traces"
echo "$stage: $SLURM_NTASKS GPUs, output_dir $out, publishing to $dest"

publish() { # src, name: one read-only copy, visible only once complete
  cp "$1" "$dest/.$2.tmp"
  chmod a-w "$dest/.$2.tmp"
  mv "$dest/.$2.tmp" "$dest/$2"
  echo "published $dest/$2"
}
# Also when the stage fails: the metrics so far and any NCCL traces. Not the .tmp files of unfinished saves. Only a
# stage that succeeded is finished: run.json, and latest points at it.
publish_outputs() {
  local rc=$? f
  for f in "$out"/*; do
    [[ -f $f && $f != *.tmp ]] && publish "$f" "${f##*/}"
  done
  for f in "$traces"/*; do
    [[ -e $f ]] && publish "$f" "nccl-traces.${f##*/}"
  done
  ((rc == 0)) && { python -m protossl_rad.tools.stage_runs finish "$dest" || rc=$?; }
  exit "$rc"
}
trap publish_outputs EXIT

# Runs as each srun task: the GPU SLURM_LOCALID among the node's visible GPUs (the trainer picks the same one),
# the task pinned to that GPU's socket.
train_task() {
  local out=$1
  shift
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
  echo "$(hostname) rank $SLURM_PROCID: GPU $idx ($bus), socket $pkg"
  exec taskset -c "$cpus" python -m protossl_rad.trainer --output-dir "$out" "$@"
}

srun --kill-on-bad-exit=1 --cpu-bind=none \
  bash -c "set -euo pipefail; $(declare -f train_task); train_task $(printf '%q ' "$out" "${args[@]}")"
