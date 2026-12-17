#!/usr/bin/env bash
# A pretrained model's checkpoint selection (protossl_rad.tools.select_checkpoint) as a stage run of
# <dataset>/<experiment> at <seed>, CPU only. Run it through slurm/submit.sh once every candidate's linear-probe stages
# have finished:
#
#   slurm/submit.sh --cpus-per-task=16 --mem=64G -- slurm/select-checkpoint.sh pretrain/protossl-mcrn 0 \
#     --candidate ep02 <export> <linear-probe run dir>... --candidate ...   (in training order, the final last)
#
# <seed> is the bootstrap's --random-seed. The stage run is PROTOSSL_RAD_SHARED_ROOT/runs/seed<seed>/<dataset>/
# <experiment>/select-checkpoint/ (protossl_rad.tools.stage_runs): if its latest run has the same options, inputs (every
# candidate's export and probe files) and code, the job only prints SKIP. Otherwise it runs in node-local
# ~/protossl-rad-run/staging/<job-id>/, and its outputs (selection.json and the chosen export, protossl_export.pth) are
# published, read-only, to the run dir's v<N>-<job-id>/ (also when it fails); latest points there if it succeeded.
set -euo pipefail

[[ -n ${SLURM_JOB_ID:-} && -n ${PROTOSSL_RAD_COMMIT:-} ]] ||
  { echo "run through slurm/submit.sh (needs a Slurm job and slurm/job.sh's env)" >&2; exit 1; }
usage="usage: slurm/select-checkpoint.sh <dataset>/<experiment> <seed> <select_checkpoint options, without
  --output-path and --random-seed>"
(($# >= 3)) || { echo "$usage" >&2; exit 1; }
run=$1 seed=$2
shift 2
[[ $run =~ ^[a-z0-9.-]+/[a-z0-9.-]+$ ]] || { echo "bad <dataset>/<experiment> $run" >&2; exit 1; }
[[ $seed =~ ^[0-9]+$ ]] || { echo "bad seed $seed" >&2; exit 1; }
for a in "$@"; do
  [[ $a == --output-path* || $a == --random-seed* ]] && { echo "$usage" >&2; exit 1; }
done

root=${PROTOSSL_RAD_RUN_ROOT:-$HOME/protossl-rad-run}
shared=${PROTOSSL_RAD_SHARED_ROOT:-/shared/gpudata/songs1/protossl-rad-shared}
module=protossl_rad.tools.select_checkpoint
args=("$@" --random-seed "$seed")
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

stage_dir=$shared/runs/seed$seed/$run/select-checkpoint
res=$(python -m protossl_rad.tools.stage_runs begin "$stage_dir" $module "${args[@]}")
read -r action dest <<<"$res"
if [[ $action == skip ]]; then
  echo "$run select-checkpoint: SKIP, $dest ran with these options, inputs and code"
  exit 0
fi
out=$root/staging/$SLURM_JOB_ID/select-checkpoint
mkdir -p "$out"
publish_outputs() { # one read-only copy of each output, visible only once complete; not unfinished .tmp files
  local f name
  for f in "$out"/*; do
    [[ -f $f && $f != *.tmp ]] || continue
    name=${f##*/}
    cp "$f" "$dest/.$name.tmp"
    chmod a-w "$dest/.$name.tmp"
    mv "$dest/.$name.tmp" "$dest/$name"
    echo "published $dest/$name"
  done
  return 0
}
# a run that fails still publishes what it wrote
trap 'rc=$?; ((rc == 0)) || publish_outputs; exit $rc' EXIT
echo "$run select-checkpoint: running, publishing to $dest"
python -m $module "${args[@]}" --output-path "$out"
publish_outputs
python -m protossl_rad.tools.stage_runs finish "$dest"
