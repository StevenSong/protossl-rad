#!/usr/bin/env bash
# ProtoSSL MCRNB's dev model on val by frozen transfer, seed 0: the final export of the kept run on mcrnb-frontal-v1
# (20 epochs, teacher momentum .998, no token KoLeo; dinov2-protossl's v1-34118), read out as pila (slurm/ila.sh
# --probe-val: learn-prototype-assignments 14 per label -> project-prototypes-supervised -> compute-embeddings ->
# linear-probe-val, the probe on val only), full train split, one 1-GPU job per dataset, on each downstream dataset's
# union label set (vindr of vindr-v4, padchest of padchest-v4: the overlap and non-overlap labels together, so the
# prototypes are assigned over all of them). Its counterpart is experiments/supproto-mcrnb-frontal-val.sh. Then
# verify_runs over every output. Every stage is a stage run, skipped if its latest run has the same options, inputs
# and code.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
DINO_SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe-val"
MODEL=protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo
WEIGHTS=$DINO_SHARED/runs/seed$SEED/pretrain/$MODEL/learn-prototypes/v1-34118/protossl_export.pth
# label set (= run dir name), its manifest, the manifest's dataset, its root
LABEL_SETS="vindr vindr-v4 vindr-cxr /opt/gpudata/cxr/vindr-cxr
padchest padchest-v4 padchest /opt/gpudata/cxr/padchest"
while read -r labels manifest dataset root; do
  [ -d $SHARED/data-manifests/$manifest ] ||
    { echo "$manifest isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
done <<<"$LABEL_SETS"
[ -f $WEIGHTS ] || { echo "no export $WEIGHTS" >&2; exit 1; }

ids="" dep="" latest=""
while read -r labels manifest dataset root; do
  data="--data-manifest $SHARED/data-manifests/$manifest --labels $labels --dataset $dataset $root"
  a=$(s --gres=gpu:1 -- slurm/ila.sh --probe-val $labels/$MODEL-pila $SEED $WEIGHTS $data)
  ids+=" $labels/$MODEL-pila $a"
  dep+=":$a"
  for stage in $STAGES; do latest+=" $SHARED/runs/seed$SEED/$labels/$MODEL-pila/$stage/latest"; done
done <<<"$LABEL_SETS"
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest)
echo "${ids# } verify $v"
