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
# ~/protossl-rad-run/train/<job-id>/. When training ends, the metrics, both exports and the push provenance are
# published to PROTOSSL_RAD_SHARED_ROOT/train/<job-id>/.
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
mkdir -p "$out"
echo "$SLURM_NTASKS GPUs, output_dir $out"

# Runs as each srun task: the GPU SLURM_LOCALID among the node's visible GPUs (train_supproto picks the same one),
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
  exec taskset -c "$cpus" python -m protossl_rad.tools.train_supproto --output-dir "$out" "$@"
}

srun --kill-on-bad-exit=1 --cpu-bind=none \
  bash -c "set -euo pipefail; $(declare -f train_task); train_task $(printf '%q ' "$out" "$@")"

dest=$shared/train/$SLURM_JOB_ID
mkdir -p "$dest"
publish() { # one copy, visible only once complete
  cp "$out/$1" "$dest/.$1.tmp"
  mv "$dest/.$1.tmp" "$dest/$1"
  echo "published $dest/$1"
}
for f in metrics.jsonl push.pt protossl_export_prepush.pth protossl_export_push.pth; do
  publish "$f"
done
