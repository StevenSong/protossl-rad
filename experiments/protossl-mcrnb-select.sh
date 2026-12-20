#!/usr/bin/env bash
# ProtoSSL MCRNB's checkpoint selection, seed 0, the same rule as experiments/supproto-mcrnb-select.sh (and the MCRN
# selections): 50 candidates, every 2 epochs (ep002 ... ep100; ProtoSSL MCRNB's teacher checkpoints at iteration
# epochs x 1,295 - 1), each read out by frozen transfer (protossl-mcrnb-ep<NNN>-pila: slurm/ila.sh,
# learn-prototype-assignments 14 per label -> project-prototypes-supervised -> compute-embeddings -> linear-probe-val
# (the probe on val only; test is for the chosen checkpoint's reported runs), one 1-GPU job per candidate and label
# set, full train split) on the criterion label sets: the overlap label sets of vindr-v3 and padchest-v3 (labels
# SupProto MCRNB is trained on; BRAX is in MCRNB's pretraining, so it is no longer a downstream set; non-overlap is
# never used for selection). Then select-checkpoint (protossl_rad.tools.select_checkpoint, defaults: criterion labels
# >= 20 val positives, a 3-checkpoint window, 1,000 paired patient-bootstrap draws) as the stage run
# pretrain/protossl-mcrnb/select-checkpoint, whose protossl_export.pth the reported runs read, and verify_runs over
# every output. ep002 ... ep098 are dinov2-protossl's trajectory exports of job 33744 (TRAJECTORY), ep100 its stage run
# v2-33744's export; ep100's run dirs are experiments/mcrnb-final-test.sh's, so its stages before the probe are
# skipped. Every stage is a stage run, skipped if its latest run has the same options, inputs and code.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
DINO_SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
MCRNB=$DINO_SHARED/runs/seed$SEED/pretrain/protossl-mcrnb
TRAJECTORY=$MCRNB/trajectory-exports/v2-33744
FINAL=$MCRNB/learn-prototypes/v2-33744/protossl_export.pth
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe-val"
# label set (= run dir name), its manifest, the manifest's dataset, its root
LABEL_SETS="vindr-overlap vindr-v3 vindr-cxr /opt/gpudata/cxr/vindr-cxr
padchest-overlap padchest-v3 padchest /opt/gpudata/cxr/padchest"
export_of() { # epoch -> the candidate's export
  if (($1 == 100)); then echo $FINAL; else echo $TRAJECTORY/protossl_export_training_$(($1 * 1295 - 1)).pth; fi
}
while read -r labels manifest dataset root; do
  [ -d $SHARED/data-manifests/$manifest ] ||
    { echo "$manifest isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
done <<<"$LABEL_SETS"
for e in $(seq 2 2 100); do
  [ -f "$(export_of $e)" ] || { echo "no ProtoSSL MCRNB export $(export_of $e)" >&2; exit 1; }
done

ids="" dep="" latest="" candidates=""
for e in $(seq -f %03g 2 2 100); do
  weights=$(export_of $((10#$e))) exp=protossl-mcrnb-ep$e-pila
  candidates+=" --candidate ep$e $weights"
  while read -r labels manifest dataset root; do
    data="--data-manifest $SHARED/data-manifests/$manifest --labels $labels --dataset $dataset $root"
    a=$(s --gres=gpu:1 -- slurm/ila.sh --probe-val $labels/$exp $SEED $weights $data)
    ids+=" $labels/$exp $a"
    dep+=":$a"
    runs=$SHARED/runs/seed$SEED/$labels/$exp
    candidates+=" $runs/linear-probe-val/latest"
    for stage in $STAGES; do latest+=" $runs/$stage/latest"; done
  done <<<"$LABEL_SETS"
done
c=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- slurm/select-checkpoint.sh pretrain/protossl-mcrnb $SEED \
  $candidates)
v=$(s -d afterok:$c --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest \
  $SHARED/runs/seed$SEED/pretrain/protossl-mcrnb/select-checkpoint/latest)
echo "${ids# } select $c verify $v"
