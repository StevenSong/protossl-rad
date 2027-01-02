#!/usr/bin/env bash
# The MCRNB models on val of the five downstream manifests with one image per patient in val and test and every label
# that can be scored (docs/data-manifests.md): VinDr-CXR and PadChest (union label sets), CheXchoNet, MIDRC SCCM VIRUS
# (ASSUMING that a condition the release doesn't list is absent) and COVID-19-NY-SBU. Frozen transfer, seed 0, full
# train split, slurm/ila.sh --probe-val (the probe on val only), one 1-GPU job per model and dataset:
# - ProtoSSL's kept run on mcrnb-frontal-v1 (dinov2-protossl's v1-34118), as pila
# - the same recipe with style augmentation, a random tone curve and random gains per frequency band on the training
#   crops (dinov2-protossl's v1-34168), as pila: does it keep the findings while reading the scanner less?
# - SupProto MCRNB (the 20-epoch run on mcrnb-frontal-v1, projected), as rila
# Then verify_runs over every output. The reference on the last three datasets is age and sex alone, without the image
# (protossl_rad.tools.age_sex_baseline, one CPU job each, skipped if it exists). CPU jobs ask for 16 CPUs, what a 4-GPU
# training job leaves free on a node. Every ila.sh stage is a stage run, skipped if its latest run has the same options,
# inputs and code; the runs on the older manifests stay as earlier versions in the same run dirs.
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
$PROTOSSL-style-aug-pila $DINO_SHARED/runs/seed$SEED/pretrain/$PROTOSSL-style-aug/learn-prototypes/v1-34168/protossl_export.pth
$SUPPROTO-rila $RUNS/pretrain/$SUPPROTO/project-prototypes-supervised/v1-34160/protossl_export.pth"
# label set (= run dir name), its manifest, the manifest's dataset (its root: /opt/gpudata/cxr/<dataset>), baseline or not
LABEL_SETS="vindr vindr-v5 vindr-cxr -
padchest padchest-v5 padchest -
chexchonet chexchonet-v2 chexchonet age-sex
midrc-sccm-virus midrc-sccm-virus-v2 midrc-sccm-virus age-sex
covid-19-ny-sbu covid-19-ny-sbu-v1 covid-19-ny-sbu age-sex"
while read -r labels manifest dataset baseline; do
  [ -d $SHARED/data-manifests/$manifest ] ||
    { echo "$manifest isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
done <<<"$LABEL_SETS"
while read -r model weights; do
  [ -f $weights ] || { echo "no export $weights" >&2; exit 1; }
done <<<"$MODELS"

ids="" dep="" latest=""
while read -r labels manifest dataset baseline; do
  data="--data-manifest $SHARED/data-manifests/$manifest --labels $labels --dataset $dataset /opt/gpudata/cxr/$dataset"
  out=$RUNS/$labels/age-sex-baseline/$manifest-val
  if [ $baseline = age-sex ] && [ -d $out ]; then
    echo "$out exists, skipped" >&2
  elif [ $baseline = age-sex ]; then
    a=$(s --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.age_sex_baseline $data --part val \
      --random-seed $SEED --output-path $out)
    ids+=" $labels/age-sex-baseline $a"
  fi
  while read -r model weights; do
    a=$(s --gres=gpu:1 -- slurm/ila.sh --probe-val $labels/$model $SEED $weights $data)
    ids+=" $labels/$model $a"
    dep+=":$a"
    for stage in $STAGES; do latest+=" $RUNS/$labels/$model/$stage/latest"; done
  done <<<"$MODELS"
done <<<"$LABEL_SETS"
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest)
echo "${ids# } verify $v"
