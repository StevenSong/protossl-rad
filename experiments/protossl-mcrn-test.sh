#!/usr/bin/env bash
# ProtoSSL MCRN on test, seed 0, two checkpoints compared: ep50 (the final, which select-checkpoint chose) and ep24
# (the unsmoothed val argmax: +.0137 over the final, paired patient-bootstrap 95% CI [+.0064, +.0212], an isolated
# spike between ep22 and ep26). Frozen transfer (protossl-mcrn-ep<NN>-pila: slurm/ila.sh, learn-prototype-assignments
# 14 per label -> project-prototypes-supervised -> compute-embeddings -> linear-probe, scored on test), one 1-GPU job
# per checkpoint and label set, full train split, on every MCRN label set: overlap and non-overlap of brax-v2,
# vindr-v3 and padchest-v3. The run dirs, exports and options are experiments/protossl-mcrn-select.sh's, so on the
# overlap sets the stages before the probe are its stage runs, skipped; only the test probe runs. Label-efficiency
# subsets and -ft wait for the comparison. Last, verify_runs checks every latest output against the inputs it
# recorded. ep24 is dinov2-protossl's trajectory export of job 33107, ep50 its stage run v1-33107's export.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
DINO_SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
MCRN=$DINO_SHARED/runs/seed$SEED/pretrain/protossl-mcrn
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe"
# epoch, its export (experiments/protossl-mcrn-select.sh's export_of: iteration epochs x 1,885 - 1)
CHECKPOINTS="24 $MCRN/trajectory-exports/v1-33107/protossl_export_training_45239.pth
50 $MCRN/learn-prototypes/v1-33107/protossl_export.pth"
# label set (= run dir name), its manifest, the manifest's dataset, its root
LABEL_SETS="brax-overlap brax-v2 brax /opt/gpudata/cxr/brax
brax-non-overlap brax-v2 brax /opt/gpudata/cxr/brax
vindr-overlap vindr-v3 vindr-cxr /opt/gpudata/cxr/vindr-cxr
vindr-non-overlap vindr-v3 vindr-cxr /opt/gpudata/cxr/vindr-cxr
padchest-overlap padchest-v3 padchest /opt/gpudata/cxr/padchest
padchest-non-overlap padchest-v3 padchest /opt/gpudata/cxr/padchest"
while read -r labels manifest dataset root; do
  [ -d $SHARED/data-manifests/$manifest ] ||
    { echo "$manifest isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
done <<<"$LABEL_SETS"
while read -r e weights; do
  [ -f $weights ] || { echo "no ProtoSSL MCRN export $weights" >&2; exit 1; }
done <<<"$CHECKPOINTS"

ids="" dep="" latest=""
while read -r e weights; do
  exp=protossl-mcrn-ep$e-pila
  while read -r labels manifest dataset root; do
    data="--data-manifest $SHARED/data-manifests/$manifest --labels $labels --dataset $dataset $root"
    a=$(s --gres=gpu:1 -- slurm/ila.sh $labels/$exp $SEED $weights $data)
    ids+=" $labels/$exp $a"
    dep+=":$a"
    for stage in $STAGES; do latest+=" $SHARED/runs/seed$SEED/$labels/$exp/$stage/latest"; done
  done <<<"$LABEL_SETS"
done <<<"$CHECKPOINTS"
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest)
echo "${ids# } verify $v"
