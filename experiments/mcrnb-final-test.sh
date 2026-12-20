#!/usr/bin/env bash
# ProtoSSL MCRNB and SupProto MCRNB on test, seed 0, the final checkpoint (epoch 100) of each arm. Frozen transfer,
# one 1-GPU job per arm and label set (slurm/ila.sh: learn-prototype-assignments 14 per label ->
# project-prototypes-supervised -> compute-embeddings -> linear-probe, scored on test), full train split only, on
# the MCRNB downstream label sets: overlap and non-overlap of vindr-v3 and padchest-v3 (BRAX is in MCRNB's
# pretraining, so it is no longer a downstream set). ProtoSSL MCRNB = protossl-mcrnb-ep100-pila, from
# dinov2-protossl's stage run v2-33744 (33627 resumed as 33744; v1-33627 is unfinished and has no export);
# SupProto MCRNB = supproto-mcrnb-ep100-rila, from experiments/supproto-mcrnb.sh's projection (its upstream push).
# Last, verify_runs checks every latest output against the inputs it recorded.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
DINO_SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
RUNS=$SHARED/runs/seed$SEED
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe"
# experiment, its export
CHECKPOINTS="protossl-mcrnb-ep100-pila $DINO_SHARED/runs/seed$SEED/pretrain/protossl-mcrnb/learn-prototypes/v2-33744/protossl_export.pth
supproto-mcrnb-ep100-rila $RUNS/pretrain/supproto-mcrnb/project-prototypes-supervised/latest/protossl_export.pth"
# label set (= run dir name), its manifest, the manifest's dataset, its root
LABEL_SETS="vindr-overlap vindr-v3 vindr-cxr /opt/gpudata/cxr/vindr-cxr
vindr-non-overlap vindr-v3 vindr-cxr /opt/gpudata/cxr/vindr-cxr
padchest-overlap padchest-v3 padchest /opt/gpudata/cxr/padchest
padchest-non-overlap padchest-v3 padchest /opt/gpudata/cxr/padchest"
while read -r labels manifest dataset root; do
  [ -d $SHARED/data-manifests/$manifest ] ||
    { echo "$manifest isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
done <<<"$LABEL_SETS"
while read -r exp weights; do
  [ -f $weights ] || { echo "no export $weights" >&2; exit 1; }
done <<<"$CHECKPOINTS"

ids="" dep="" latest=""
while read -r exp weights; do
  while read -r labels manifest dataset root; do
    data="--data-manifest $SHARED/data-manifests/$manifest --labels $labels --dataset $dataset $root"
    a=$(s --gres=gpu:1 -- slurm/ila.sh $labels/$exp $SEED $weights $data)
    ids+=" $labels/$exp $a"
    dep+=":$a"
    for stage in $STAGES; do latest+=" $RUNS/$labels/$exp/$stage/latest"; done
  done <<<"$LABEL_SETS"
done <<<"$CHECKPOINTS"
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest)
echo "${ids# } verify $v"
