#!/usr/bin/env bash
# Frozen transfer of a pretrained bank to a downstream dataset, ProtoSSL's ila experiments in one job on 1 GPU:
# learn-prototype-assignments -> project-prototypes-supervised -> compute-embeddings (protossl_rad.trainer), then the
# linear probe (protossl_rad.tools.probe_embeddings). Each stage reads the previous stage's export. Run it through
# slurm/submit.sh:
#
#   slurm/submit.sh --gres=gpu:1 -- slurm/ila.sh <exp-name> <export> <export sha256> \
#     --data-manifest <downstream data manifest> --data-manifest-sha256 <its provenance.json sha256> \
#     --labels <label set> --dataset <downstream dataset> <its root> \
#     [other trainer options, e.g. --train-subset 256, --n-prototypes-per-label 14]
#
# <exp-name> names the experiment (as ProtoSSL's: pila from a ProtoSSL MCR export, rila from a projected SupProto MCR
# export). The stages run in node-local ~/protossl-rad-run/runs/<job-id>/<exp-name>/<stage>/; when the job ends, every
# file they wrote is published to PROTOSSL_RAD_SHARED_ROOT/runs/<job-id>/<exp-name>/<stage>/ (probe/: report.json,
# probs.pt).
set -euo pipefail

[[ -n ${SLURM_JOB_ID:-} && -n ${PROTOSSL_RAD_COMMIT:-} ]] ||
  { echo "run through slurm/submit.sh (needs a Slurm job and slurm/job.sh's env)" >&2; exit 1; }
usage="usage: slurm/ila.sh <exp-name> <export> <export sha256> <trainer options, without --pipeline-stage,
  --output-dir, --pretrained-weights>"
(($# >= 3)) || { echo "$usage" >&2; exit 1; }
exp=$1 weights=$2 sha=$3
shift 3
[[ $exp =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad exp-name $exp" >&2; exit 1; }
((${SLURM_GPUS_ON_NODE:-0} == 1 && SLURM_NTASKS == 1)) ||
  { echo "1 GPU, 1 task: --gres=gpu:1 (got ${SLURM_GPUS_ON_NODE:-0} GPUs, $SLURM_NTASKS tasks)" >&2; exit 1; }

root=${PROTOSSL_RAD_RUN_ROOT:-$HOME/protossl-rad-run}
shared=${PROTOSSL_RAD_SHARED_ROOT:-/shared/gpudata/songs1/protossl-rad-shared}
out=$root/runs/$SLURM_JOB_ID/$exp
dest=$shared/runs/$SLURM_JOB_ID/$exp
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2)) OPENBLAS_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2))
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$out"

publish() { # src, stage/name: one copy, visible only once complete
  mkdir -p "$dest/${2%/*}"
  cp "$1" "$dest/${2%/*}/.${2##*/}.tmp"
  mv "$dest/${2%/*}/.${2##*/}.tmp" "$dest/$2"
  echo "published $dest/$2"
}
# Also when a stage fails: what the stages wrote so far. Not the .tmp files of unfinished saves.
publish_outputs() {
  local rc=$? f
  for f in "$out"/*/*; do
    [[ -f $f && $f != *.tmp ]] && publish "$f" "${f#"$out"/}"
  done
  exit "$rc"
}
trap publish_outputs EXIT

stage() { # stage, its weights, their sha256, trainer options
  local name=$1 w=$2 s=$3
  shift 3
  echo "$exp $name from $w"
  python -m protossl_rad.trainer --pipeline-stage "$name" --output-dir "$out/$name" \
    --pretrained-weights "$w" --pretrained-weights-sha256 "$s" "$@"
}
next() { # the stage's export and its sha256
  local export=$out/$1/protossl_export.pth
  echo "$export" "$(sha256sum "$export" | cut -d' ' -f1)"
}

stage learn-prototype-assignments "$weights" "$sha" "$@"
read -r weights sha < <(next learn-prototype-assignments)
stage project-prototypes-supervised "$weights" "$sha" "$@"
read -r weights sha < <(next project-prototypes-supervised)
stage compute-embeddings "$weights" "$sha" "$@"
python -m protossl_rad.tools.probe_embeddings --prototype-embeddings "$out/compute-embeddings/embeddings.pt" \
  --output-path "$out/probe" --device cuda
