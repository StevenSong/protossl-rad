#!/usr/bin/env bash
# One stage of ProtoSSL's pipeline (protossl_rad.trainer --pipeline-stage), one srun task per GPU, as a stage run of
# <dataset>/<experiment> at <seed> (protossl_rad.tools.stage_runs). Run it through slurm/submit.sh.
# learn-prototypes-supervised as SupProto MCR: 1 whole node, 4 GPUs x 80 = a global batch of 320:
#
#   slurm/submit.sh -N1 --ntasks-per-node=4 --gres=gpu:4 -- slurm/trainer.sh pretrain/supproto-mcr 0 \
#     --pipeline-stage learn-prototypes-supervised \
#     --data-manifest <data manifest dir> --labels chexbert14 \
#     --dataset chexpertplus <root> --dataset mimic-cxr <root> --dataset rexgradient <root> \
#     --pretrained-weights <dinov2_vitb14_pretrain.pth> [other trainer options]
#
# or as ProtoSSL MCRN ran (dinov2-protossl job 33107): 2 whole nodes, 8 GPUs x 40:
#
#   slurm/submit.sh -N2 --ntasks-per-node=4 --gres=gpu:4 -- slurm/trainer.sh pretrain/supproto-mcrn 0 \
#     --pipeline-stage learn-prototypes-supervised --batch-size-per-gpu 40 ...
#
# project-prototypes-supervised runs the same way on fewer GPUs if wanted; the other stages take 1 GPU, 1 task
# (--gres=gpu:1). Several nodes: only whole nodes (--gres=gpu:4), an even count, as dinov2-protossl's slurm/train.sh
# at 52076ce. The rails aren't routed to each other, and NCCL rings that cross from one rail to the other between nodes
# hang, so NCCL uses rings only, over the two rail NICs, and every other node lists its GPUs in reverse: each
# inter-node hop stays on one rail (needs NCCL >= 2.30.7, pinned in pyproject.toml; 2.26.2 hung dinov2-protossl's
# 31297). Ranks in Slurm's default block order (the ring follows it), MASTER_ADDR = the first node. Only rank 0 writes
# the outputs, on the first node, where this batch step runs; the other nodes' NCCL flight recorder dumps stay in their
# node-local staging dirs. dinov2-protossl's single-rail multi-node path (--gres=gpu:h200_rail0:2) isn't ported. The
# stage's run dir is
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
nodes=$SLURM_JOB_NUM_NODES
# One task per GPU, the same count on every node.
[[ $SLURM_TASKS_PER_NODE =~ ^([0-9]+)(\(x[0-9]+\))?$ ]] ||
  { echo "uneven tasks per node ($SLURM_TASKS_PER_NODE); use --ntasks-per-node" >&2; exit 1; }
tasks_per_node=${BASH_REMATCH[1]}
((tasks_per_node == ${SLURM_GPUS_ON_NODE:-0})) ||
  { echo "need one task per GPU: $tasks_per_node tasks, ${SLURM_GPUS_ON_NODE:-0} GPUs per node" >&2; exit 1; }
((SLURM_NTASKS <= 8)) || { echo "at most 8 GPUs per job (cluster policy)" >&2; exit 1; }
reverse_odd_nodes=0
if ((nodes > 1)); then
  # the GRES as requested (untyped whole nodes: gres/gpu:4)
  tres=$(scontrol show job "$SLURM_JOB_ID" | grep -o 'TresPerNode=[^ ]*' | cut -d= -f2)
  [[ $tres =~ gres/gpu:4$ ]] && ((nodes % 2 == 0)) || {
    echo "several nodes need --gres=gpu:4 on an even number of nodes; got $tres on $nodes nodes:" \
      "cross-rail rings hang (see the top of this script)" >&2
    exit 1
  }
  nics=rocep80s0,rocep203s0 # the rail-0 and rail-1 RoCE NICs (the OOB NIC must never carry NCCL)
  for nic in ${nics//,/ }; do
    [[ -e /sys/class/infiniband/$nic ]] || { echo "no NIC $nic on $(hostname)" >&2; exit 1; }
  done
  export NCCL_IB_HCA="=$nics" # exact match: only these NICs
  export NCCL_ALGO=Ring
  reverse_odd_nodes=1
  # the rings and every hop in the log, the only record of them (no sacct): the cross-socket hops inside a node must
  # be SHM/direct, never NET (31297's hang)
  export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
  MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
  export MASTER_ADDR
  echo "$nodes whole nodes on both rails: NCCL_ALGO=Ring, NCCL_IB_HCA=$NCCL_IB_HCA, GPUs reversed on odd nodes," \
    "MASTER_ADDR $MASTER_ADDR"
fi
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
echo "$stage: $SLURM_NTASKS GPUs on $nodes node(s), output_dir $out, publishing to $dest"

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

# Runs as each srun task: the GPU SLURM_LOCALID among the node's visible GPUs (the trainer picks the same one; on odd
# nodes of a multi-node job the GPUs in reverse order), the task pinned to that GPU's socket.
train_task() {
  local out=$1 traces=$2 reverse=$3
  shift 3
  local gpus idx bus first pkg cpus i
  IFS=, read -ra gpus <<<"$CUDA_VISIBLE_DEVICES"
  if ((reverse && SLURM_NODEID % 2)); then
    local reversed=()
    for ((i = ${#gpus[@]} - 1; i >= 0; i--)); do reversed+=("${gpus[i]}"); done
    gpus=("${reversed[@]}")
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${gpus[*]}")
    export CUDA_VISIBLE_DEVICES
  fi
  idx=${gpus[$SLURM_LOCALID]}
  bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$idx") # 00000000:1B:00.0
  bus=${bus,,}
  bus=${bus#0000} # sysfs has a 4-digit domain
  first=$(cut -d, -f1 "/sys/bus/pci/devices/$bus/local_cpulist" | cut -d- -f1)
  pkg=$(cat "/sys/devices/system/cpu/cpu$first/topology/physical_package_id")
  cpus=$(grep -lx "$pkg" /sys/devices/system/cpu/cpu[0-9]*/topology/physical_package_id |
    sed -E 's|.*/cpu([0-9]+)/.*|\1|' | sort -n | paste -sd,)
  echo "$(hostname) rank $SLURM_PROCID: GPU $idx ($bus), socket $pkg, CUDA_VISIBLE_DEVICES $CUDA_VISIBLE_DEVICES"
  mkdir -p "$traces" # the other nodes' (the batch step made the first node's)
  exec taskset -c "$cpus" python -m protossl_rad.trainer --output-dir "$out" "$@"
}

srun --kill-on-bad-exit=1 --cpu-bind=none \
  bash -c "set -euo pipefail; $(declare -f train_task); train_task $(printf '%q ' "$out" "$traces" "$reverse_odd_nodes" "${args[@]}")"
