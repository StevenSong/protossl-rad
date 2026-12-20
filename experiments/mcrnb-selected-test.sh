#!/usr/bin/env bash
# ProtoSSL MCRNB and SupProto MCRNB on test, seed 0, the checkpoint each arm's val selection chose
# (experiments/{protossl,supproto}-mcrnb-select.sh): ProtoSSL MCRNB ep066 (smoothed argmax - final +.0153,
# paired patient-bootstrap 95% CI [+.0086, +.0219]; select-checkpoint v1-34041) and SupProto MCRNB ep038 (+.0807
# [+.0650, +.0971]; v1-33939). The finals (ep100) are experiments/mcrnb-final-test.sh's. Frozen transfer, one 1-GPU
# job per arm and label set (slurm/ila.sh: learn-prototype-assignments 14 per label -> project-prototypes-supervised
# -> compute-embeddings -> linear-probe, scored on test), full train split only, on the MCRNB downstream label sets:
# overlap and non-overlap of vindr-v3 and padchest-v3. The exports are the selection's candidate files (byte-equal
# to each select-checkpoint's protossl_export.pth), so on the overlap sets the stages before the probe are the
# selection's stage runs, skipped; only the test probe runs. Last, verify_runs checks every latest output against
# the inputs it recorded.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
DINO_SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
RUNS=$SHARED/runs/seed$SEED
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe"
# experiment, its export (ProtoSSL ep066: dinov2-protossl's trajectory export at iteration 66 x 1,295 - 1;
# SupProto ep038: experiments/supproto-mcrnb-select.sh's push)
CHECKPOINTS="protossl-mcrnb-ep066-pila $DINO_SHARED/runs/seed$SEED/pretrain/protossl-mcrnb/trajectory-exports/v2-33744/protossl_export_training_85469.pth
supproto-mcrnb-ep038-rila $RUNS/pretrain/supproto-mcrnb-ep038/project-prototypes-supervised/latest/protossl_export.pth"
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
