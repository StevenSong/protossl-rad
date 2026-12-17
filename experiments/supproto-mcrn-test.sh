#!/usr/bin/env bash
# SupProto MCRN on test, seed 0, two checkpoints compared, paired as experiments/protossl-mcrn-test.sh's: ep50 (the
# final) and ep38 (the unsmoothed val argmax: +.0124 over the final, paired patient-bootstrap 95% CI [+.0070,
# +.0177]; select-checkpoint's smoothed rule chose its neighbour ep40, +.0092 [+.0048, +.0133]). Frozen transfer
# (supproto-mcrn-ep<NN>-rila: slurm/ila.sh, learn-prototype-assignments 14 per label -> project-prototypes-supervised
# -> compute-embeddings -> linear-probe, scored on test) from each checkpoint's upstream push, one 1-GPU job per
# checkpoint and label set, full train split, on every MCRN label set: overlap and non-overlap of brax-v2, vindr-v3
# and padchest-v3. The run dirs, exports and options are experiments/supproto-mcrn-select.sh's, so on the overlap
# sets the stages before the probe are its stage runs, skipped; only the test probe runs. Label-efficiency subsets
# and -ft wait for the comparison. Last, verify_runs checks every latest output against the inputs it recorded.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
SEED=0
RUNS=$SHARED/runs/seed$SEED
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe"
# epoch, its projected export (ep38: experiments/supproto-mcrn-select.sh's push, ep50: experiments/supproto-mcrn.sh's
# projection)
CHECKPOINTS="38 $RUNS/pretrain/supproto-mcrn-ep38/project-prototypes-supervised/latest/protossl_export.pth
50 $RUNS/pretrain/supproto-mcrn/project-prototypes-supervised/latest/protossl_export.pth"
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
  [ -f $weights ] || { echo "no SupProto MCRN export $weights" >&2; exit 1; }
done <<<"$CHECKPOINTS"

ids="" dep="" latest=""
while read -r e weights; do
  exp=supproto-mcrn-ep$e-rila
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
