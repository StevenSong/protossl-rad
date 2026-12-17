#!/usr/bin/env bash
# Frozen transfer of a pretrained bank to a downstream dataset, ProtoSSL's ila experiments in one job on 1 GPU:
# learn-prototype-assignments -> project-prototypes-supervised -> compute-embeddings (protossl_rad.trainer), then
# linear-probe (protossl_rad.tools.probe_embeddings, scored on test). As in ProtoSSL, the GPU only runs the forward
# passes (activations on the training images, the projection's search, the embeddings); the assignment and the probe
# run on the CPU. Run it through slurm/submit.sh:
#
#   slurm/submit.sh --gres=gpu:1 -- slurm/ila.sh [--fine-tune] [--probe-val] <dataset>/<experiment> <seed> <export> \
#     --data-manifest <downstream data manifest> --labels <label set> --dataset <downstream dataset> <its root> \
#     [other trainer options, e.g. --train-subset 256, --n-prototypes-per-label 14]
#
# --fine-tune then runs ProtoSSL's <experiment>-ft as well, from the assigned export: learn-prototypes-supervised
# (downstream: backbone and bank fine-tuned until validation stops improving) -> project-prototypes-supervised ->
# compute-embeddings -> linear-probe, in <dataset>/<experiment>-ft/, with the same trainer options. --probe-val scores
# the probe on val instead (checkpoint selection, protossl_rad.tools.select_checkpoint), as the stage linear-probe-val,
# so it never replaces a test probe's latest; the stages before it are the same either way.
# <experiment> as ProtoSSL's, e.g. protossl-mcr-pila (from a ProtoSSL MCR export), supproto-mcr-rila (from a projected
# SupProto MCR export); <dataset> the downstream data, a training subset as a suffix (brax-256). <seed> is every
# stage's --seed and the probe's --random-seed. Each stage is a stage run (protossl_rad.tools.stage_runs) in
# PROTOSSL_RAD_SHARED_ROOT/runs/seed<seed>/<dataset>/<experiment>/<stage>/ and reads the previous stage's latest/
# there: a stage whose latest run has the same options, inputs and code is skipped, otherwise it runs in node-local
# ~/protossl-rad-run/staging/<job-id>/, and every file it wrote is published, read-only, to the run dir's
# v<N>-<job-id>/ (also when it fails); latest points there if it succeeded.
set -euo pipefail

[[ -n ${SLURM_JOB_ID:-} && -n ${PROTOSSL_RAD_COMMIT:-} ]] ||
  { echo "run through slurm/submit.sh (needs a Slurm job and slurm/job.sh's env)" >&2; exit 1; }
usage="usage: slurm/ila.sh [--fine-tune] [--probe-val] <dataset>/<experiment> <seed> <export> <trainer options,
  without --pipeline-stage, --output-dir, --pretrained-weights and --seed>"
fine_tune= probe=(linear-probe)
while [[ ${1:-} == --fine-tune || ${1:-} == --probe-val ]]; do
  [[ $1 == --fine-tune ]] && fine_tune=1 || probe=(linear-probe-val --part val)
  shift
done
(($# >= 3)) || { echo "$usage" >&2; exit 1; }
run=$1 seed=$2 weights=$3
shift 3
[[ $run =~ ^[a-z0-9.-]+/[a-z0-9.-]+$ ]] || { echo "bad <dataset>/<experiment> $run" >&2; exit 1; }
[[ $seed =~ ^[0-9]+$ ]] || { echo "bad seed $seed" >&2; exit 1; }
for a in "$@"; do
  [[ $a == --pipeline-stage* || $a == --output-dir* || $a == --pretrained-weights* || $a == --seed* ]] &&
    { echo "$usage" >&2; exit 1; }
done
# Slurm sets SLURM_NTASKS only when a task count was asked for; otherwise the job has 1
((${SLURM_GPUS_ON_NODE:-0} == 1 && ${SLURM_NTASKS:-1} == 1)) ||
  { echo "1 GPU, 1 task: --gres=gpu:1 (got ${SLURM_GPUS_ON_NODE:-0} GPUs, ${SLURM_NTASKS:-1} tasks)" >&2; exit 1; }

root=${PROTOSSL_RAD_RUN_ROOT:-$HOME/protossl-rad-run}
shared=${PROTOSSL_RAD_SHARED_ROOT:-/shared/gpudata/songs1/protossl-rad-shared}
runs=$shared/runs/seed$seed/$run
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2)) OPENBLAS_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2))
export CUDA_DEVICE_ORDER=PCI_BUS_ID

out= dest= # the running stage's staging and version dirs
publish() { # src, name: one read-only copy, visible only once complete
  cp "$1" "$dest/.$2.tmp"
  chmod a-w "$dest/.$2.tmp"
  mv "$dest/.$2.tmp" "$dest/$2"
  echo "published $dest/$2"
}
publish_outputs() { # not the .tmp files of unfinished saves
  local f
  for f in "$out"/*; do
    [[ -f $f && $f != *.tmp ]] && publish "$f" "${f##*/}"
  done
  return 0
}
# a stage that fails still publishes what it wrote
on_exit() {
  local rc=$?
  [[ -n $dest ]] && publish_outputs
  exit "$rc"
}
trap on_exit EXIT

run_stage() { # stage, module, its output option, its other options
  local name=$1 module=$2 output=$3 res action
  shift 3
  res=$(python -m protossl_rad.tools.stage_runs begin "$runs/$name" "$module" "$@")
  read -r action dest <<<"$res"
  if [[ $action == skip ]]; then
    echo "$run $name: SKIP, $dest ran with these options, inputs and code"
    dest=
    return
  fi
  out=$root/staging/$SLURM_JOB_ID/${run#*/}/$name # an experiment and its -ft share stage names
  mkdir -p "$out"
  echo "$run $name: running, publishing to $dest"
  python -m "$module" "$@" "$output" "$out"
  publish_outputs
  python -m protossl_rad.tools.stage_runs finish "$dest"
  dest=
}

trainer=(protossl_rad.trainer --output-dir --seed "$seed")
evaluate() { # source stage, trainer options: the bank of its latest export projected, embedded, probed
  local source=$1
  shift
  run_stage project-prototypes-supervised "${trainer[@]}" --pipeline-stage project-prototypes-supervised \
    --pretrained-weights "$runs/$source/latest/protossl_export.pth" "$@"
  run_stage compute-embeddings "${trainer[@]}" --pipeline-stage compute-embeddings \
    --pretrained-weights "$runs/project-prototypes-supervised/latest/protossl_export.pth" "$@"
  run_stage "${probe[0]}" protossl_rad.tools.probe_embeddings --output-path \
    --prototype-embeddings "$runs/compute-embeddings/latest/embeddings.pt" --random-seed "$seed" "${probe[@]:1}"
}
run_stage learn-prototype-assignments "${trainer[@]}" --pipeline-stage learn-prototype-assignments \
  --pretrained-weights "$weights" "$@"
evaluate learn-prototype-assignments "$@"
if [[ -n $fine_tune ]]; then
  assigned=$runs/learn-prototype-assignments/latest/protossl_export.pth
  run=$run-ft runs=$runs-ft
  run_stage learn-prototypes-supervised "${trainer[@]}" --pipeline-stage learn-prototypes-supervised \
    --pretrained-weights "$assigned" "$@"
  evaluate learn-prototypes-supervised "$@"
fi
