#!/usr/bin/env bash
# The two MCRNB models on val of the semantically non-overlapping downstream pair, CheXchoNet (echo labels SLVH and DLV)
# and MIDRC SCCM VIRUS (14 comorbidities, ASSUMING that a condition the release doesn't list is absent), by frozen
# transfer, seed 0, full train split: ProtoSSL's kept run on mcrnb-frontal-v1 (dinov2-protossl's v1-34118) as pila and
# SupProto MCRNB (the 20-epoch run on mcrnb-frontal-v1, projected) as rila, each slurm/ila.sh --probe-val as in
# experiments/{protossl,supproto}-mcrnb-frontal-val.sh, one 1-GPU job per model and dataset. Then verify_runs over every
# output. The reference is age and sex alone, without the image (protossl_rad.tools.age_sex_baseline, one CPU job per
# dataset, skipped if it exists). CPU jobs ask for 16 CPUs, what a 4-GPU training job leaves free on a node. Every
# ila.sh stage is a stage run, skipped if its latest run has the same options, inputs and code.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
DINO_SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
RUNS=$SHARED/runs/seed$SEED
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe-val"
PROTOSSL=protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo
SUPPROTO=supproto-mcrnb-frontal-20ep
# experiment, its export
MODELS="$PROTOSSL-pila $DINO_SHARED/runs/seed$SEED/pretrain/$PROTOSSL/learn-prototypes/v1-34118/protossl_export.pth
$SUPPROTO-rila $RUNS/pretrain/$SUPPROTO/project-prototypes-supervised/latest/protossl_export.pth"
DATASETS="chexchonet midrc-sccm-virus" # also the label set and the run dir name; manifest <name>-v1
for name in $DATASETS; do
  [ -d $SHARED/data-manifests/$name-v1 ] ||
    { echo "$name-v1 isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
done
while read -r model weights; do
  [ -f $weights ] || { echo "no export $weights" >&2; exit 1; }
done <<<"$MODELS"

ids="" dep="" latest=""
for name in $DATASETS; do
  data="--data-manifest $SHARED/data-manifests/$name-v1 --labels $name --dataset $name /opt/gpudata/cxr/$name"
  out=$RUNS/$name/age-sex-baseline/val
  if [ -d $out ]; then
    echo "$out exists, skipped" >&2
  else
    a=$(s --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.age_sex_baseline $data --part val \
      --random-seed $SEED --output-path $out)
    ids+=" $name/age-sex-baseline $a"
  fi
  while read -r model weights; do
    a=$(s --gres=gpu:1 -- slurm/ila.sh --probe-val $name/$model $SEED $weights $data)
    ids+=" $name/$model $a"
    dep+=":$a"
    for stage in $STAGES; do latest+=" $RUNS/$name/$model/$stage/latest"; done
  done <<<"$MODELS"
done
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest)
echo "${ids# } verify $v"
