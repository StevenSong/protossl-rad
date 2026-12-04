#!/usr/bin/env bash
# Frozen downstream transfer (protossl_rad.tools.downstream_frozen) on one GPU. Run it through slurm/submit.sh:
#
#   slurm/submit.sh --gres=gpu:1 -- slurm/downstream_frozen.sh \
#     --pretrained <protossl-vit-v1 export> --pretrained-sha256 <sha256> \
#     --dataset <downstream dataset name> <its root> [other downstream_frozen options]
#
# --output-dir is set here: node-local ~/protossl-rad-run/downstream/<job-id>/. When the job ends, the report, the
# assigned bank, the probe probabilities and the features are published to
# PROTOSSL_RAD_SHARED_ROOT/downstream/<job-id>/, as far as they exist.
set -euo pipefail

[[ -n ${SLURM_JOB_ID:-} && -n ${PROTOSSL_RAD_COMMIT:-} ]] ||
  { echo "run through slurm/submit.sh (needs a Slurm job and slurm/job.sh's env)" >&2; exit 1; }
(($#)) || { echo "usage: slurm/downstream_frozen.sh <downstream_frozen options, without --output-dir>" >&2; exit 1; }

root=${PROTOSSL_RAD_RUN_ROOT:-$HOME/protossl-rad-run}
shared=${PROTOSSL_RAD_SHARED_ROOT:-/shared/gpudata/songs1/protossl-rad-shared}
out=$root/downstream/$SLURM_JOB_ID
# One torch thread per physical core of the task's CPU share.
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2)) OPENBLAS_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2))
mkdir -p "$out"
echo "output_dir $out"

dest=$shared/downstream/$SLURM_JOB_ID
publish() { # src, name: one copy, visible only once complete
  mkdir -p "$dest"
  cp "$1" "$dest/.$2.tmp"
  mv "$dest/.$2.tmp" "$dest/$2"
  echo "published $dest/$2"
}
publish_outputs() {
  local rc=$? f
  for f in report.json assigned_bank.pt probs.pt features.pt; do
    [[ -e $out/$f ]] && publish "$out/$f" "$f"
  done
  exit "$rc"
}
trap publish_outputs EXIT

python -m protossl_rad.tools.downstream_frozen --output-dir "$out" "$@"
