#!/usr/bin/env bash
# SupProto MCRNB's dev models on val by frozen transfer, seed 0: the projected finals of the two budgets on
# mcrnb-frontal-v1 (experiments/supproto-mcrnb-frontal.sh, 10 and 20 epochs; this readout is what picks one) and, as
# the reference, SupProto MCRNB ep038 on mcrnb-v1 (experiments/supproto-mcrnb-select.sh). Read out as rila as
# experiments/protossl-mcrnb-frontal-val.sh reads out ProtoSSL's as pila (slurm/ila.sh --probe-val:
# learn-prototype-assignments 14 per label -> project-prototypes-supervised -> compute-embeddings -> linear-probe-val,
# the probe on val only), full train split, one 1-GPU job per model and dataset, on each downstream dataset's union
# label set (vindr of vindr-v4, padchest of padchest-v4). Then verify_runs over every output. Every stage is a stage
# run, skipped if its latest run has the same options, inputs and code.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
SEED=0
RUNS=$SHARED/runs/seed$SEED
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe-val"
MODELS="supproto-mcrnb-frontal-10ep supproto-mcrnb-frontal-20ep supproto-mcrnb-ep038"
# label set (= run dir name), its manifest, the manifest's dataset, its root
LABEL_SETS="vindr vindr-v4 vindr-cxr /opt/gpudata/cxr/vindr-cxr
padchest padchest-v4 padchest /opt/gpudata/cxr/padchest"
while read -r labels manifest dataset root; do
  [ -d $SHARED/data-manifests/$manifest ] ||
    { echo "$manifest isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
done <<<"$LABEL_SETS"
export_of() { echo $RUNS/pretrain/$1/project-prototypes-supervised/latest/protossl_export.pth; } # model -> its export
for model in $MODELS; do
  [ -f "$(export_of $model)" ] || { echo "no export $(export_of $model)" >&2; exit 1; }
done

ids="" dep="" latest=""
for model in $MODELS; do
  while read -r labels manifest dataset root; do
    data="--data-manifest $SHARED/data-manifests/$manifest --labels $labels --dataset $dataset $root"
    a=$(s --gres=gpu:1 -- slurm/ila.sh --probe-val $labels/$model-rila $SEED "$(export_of $model)" $data)
    ids+=" $labels/$model-rila $a"
    dep+=":$a"
    for stage in $STAGES; do latest+=" $RUNS/$labels/$model-rila/$stage/latest"; done
  done <<<"$LABEL_SETS"
done
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest)
echo "${ids# } verify $v"
