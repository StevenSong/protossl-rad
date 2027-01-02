#!/usr/bin/env bash
# ProtoSSL's run with larger global crops on val: dinov2-protossl's v1-34169, the recipe of v1-34118 with global crops of
# 80 to 100% of the image instead of 50 to 100% (aimed at findings at the edges of the lungs; no style augmentation).
# Read out as experiments/mcrnb-one-image-val.sh reads out the other MCRNB models, whose runs are the comparison: pila,
# seed 0, full train split, slurm/ila.sh --probe-val (the probe on val only), one 1-GPU job per dataset, on the five
# downstream manifests with one image per patient. Then verify_runs over every output. While the export isn't published
# yet, the jobs wait for its training job. Every stage is a stage run, skipped if its latest run has the same options,
# inputs and code.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
DINO_SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe-val"
MODEL=protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-global-scale-0.8
TRAINING=34169
WEIGHTS=$DINO_SHARED/runs/seed$SEED/pretrain/$MODEL/learn-prototypes/v1-$TRAINING/protossl_export.pth
# label set (= run dir name), its manifest, the manifest's dataset (its root: /opt/gpudata/cxr/<dataset>)
LABEL_SETS="vindr vindr-v5 vindr-cxr
padchest padchest-v5 padchest
chexchonet chexchonet-v2 chexchonet
midrc-sccm-virus midrc-sccm-virus-v2 midrc-sccm-virus
covid-19-ny-sbu covid-19-ny-sbu-v1 covid-19-ny-sbu"
while read -r labels manifest dataset; do
  [ -d $SHARED/data-manifests/$manifest ] ||
    { echo "$manifest isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
done <<<"$LABEL_SETS"
wait=""
[ -f $WEIGHTS ] || wait="-d afterok:$TRAINING"

ids="" dep="" latest=""
while read -r labels manifest dataset; do
  a=$(s $wait --gres=gpu:1 -- slurm/ila.sh --probe-val $labels/$MODEL-pila $SEED $WEIGHTS \
    --data-manifest $SHARED/data-manifests/$manifest --labels $labels --dataset $dataset /opt/gpudata/cxr/$dataset)
  ids+=" $labels/$MODEL-pila $a"
  dep+=":$a"
  for stage in $STAGES; do latest+=" $SHARED/runs/seed$SEED/$labels/$MODEL-pila/$stage/latest"; done
done <<<"$LABEL_SETS"
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest)
echo "${ids# } verify $v"
