#!/usr/bin/env bash
# SupProto MCRN's checkpoint selection, seed 0, the same rule as experiments/protossl-mcrn-select.sh: 25 candidates,
# every 2 epochs (ep02 ... ep50), each SupProto's own upstream push (project-prototypes-supervised on mcrn-v1's
# training images, 1 GPU, as stage run pretrain/supproto-mcrn-ep<NN>; ep50's is experiments/supproto-mcrn.sh's, also
# on 1 GPU) read out by frozen transfer (supproto-mcrn-ep<NN>-rila: slurm/ila.sh, learn-prototype-assignments 14 per
# label -> project-prototypes-supervised -> compute-embeddings -> linear-probe-val (the probe on val only; test is for
# the chosen checkpoint's reported runs), one 1-GPU job per candidate and label set, full train split) on the
# criterion label sets: the overlap label sets of brax-v2, vindr-v3 and padchest-v3 (non-overlap is never used for
# selection). Then select-checkpoint (protossl_rad.tools.select_checkpoint, defaults: criterion labels >= 20 val
# positives, a 3-checkpoint window, 1,000 paired patient-bootstrap draws) as the stage run
# pretrain/supproto-mcrn/select-checkpoint, whose protossl_export.pth the reported runs read, and verify_runs over
# every output. Needs experiments/supproto-mcrn.sh's learn stage (its epoch exports) and projection. Every stage is a
# stage run, skipped if its latest run has the same options, inputs and code. Check each push's source_reproduced in
# its metrics.jsonl.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
SEED=0
RUNS=$SHARED/runs/seed$SEED
LEARNED=$RUNS/pretrain/supproto-mcrn/learn-prototypes-supervised/latest
FINAL=$RUNS/pretrain/supproto-mcrn/project-prototypes-supervised/latest/protossl_export.pth
MCRN="--data-manifest $SHARED/data-manifests/mcrn-v1 --labels intersection10
  --dataset chexpertplus /opt/gpudata/cxr/chexpertplus --dataset mimic-cxr /opt/gpudata/cxr/mimic-cxr
  --dataset rexgradient /opt/gpudata/cxr/rexgradient --dataset chestx-ray14 /opt/gpudata/cxr/chestx-ray14"
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe-val"
# label set (= run dir name), its manifest, the manifest's dataset, its root
LABEL_SETS="brax-overlap brax-v2 brax /opt/gpudata/cxr/brax
vindr-overlap vindr-v3 vindr-cxr /opt/gpudata/cxr/vindr-cxr
padchest-overlap padchest-v3 padchest /opt/gpudata/cxr/padchest"
while read -r labels manifest dataset root; do
  [ -d $SHARED/data-manifests/$manifest ] ||
    { echo "$manifest isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
done <<<"$LABEL_SETS"
# to submit while experiments/supproto-mcrn.sh still runs: SBATCH_DEPENDENCY=afterok:<its verify job> bash <this>.
# sbatch takes it as the dependency of every job without its own -d (the pushes, ep50's readouts), the rest follow
if [[ -z ${SBATCH_DEPENDENCY:-} ]]; then
  for e in $(seq -f %03g 2 2 48); do
    [ -f $LEARNED/protossl_export_epoch$e.pth ] ||
      { echo "no $LEARNED/protossl_export_epoch$e.pth: run experiments/supproto-mcrn.sh first" >&2; exit 1; }
  done
  [ -f $FINAL ] || { echo "no SupProto MCRN projection: run experiments/supproto-mcrn.sh first" >&2; exit 1; }
fi

ids="" dep="" latest="" candidates=""
for e in $(seq -f %02g 2 2 50); do
  if ((10#$e == 50)); then
    weights=$FINAL after=""
  else
    p=$(s -N1 --ntasks-per-node=1 --gres=gpu:1 -- slurm/trainer.sh pretrain/supproto-mcrn-ep$e $SEED \
      --pipeline-stage project-prototypes-supervised $MCRN --pretrained-weights $LEARNED/protossl_export_epoch0$e.pth)
    ids+=" pretrain/supproto-mcrn-ep$e $p"
    weights=$RUNS/pretrain/supproto-mcrn-ep$e/project-prototypes-supervised/latest/protossl_export.pth
    after="-d afterok:$p"
    latest+=" $RUNS/pretrain/supproto-mcrn-ep$e/project-prototypes-supervised/latest"
  fi
  exp=supproto-mcrn-ep$e-rila
  candidates+=" --candidate ep$e $weights"
  while read -r labels manifest dataset root; do
    data="--data-manifest $SHARED/data-manifests/$manifest --labels $labels --dataset $dataset $root"
    a=$(s $after --gres=gpu:1 -- slurm/ila.sh --probe-val $labels/$exp $SEED $weights $data)
    ids+=" $labels/$exp $a"
    dep+=":$a"
    candidates+=" $RUNS/$labels/$exp/linear-probe-val/latest"
    for stage in $STAGES; do latest+=" $RUNS/$labels/$exp/$stage/latest"; done
  done <<<"$LABEL_SETS"
done
c=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- slurm/select-checkpoint.sh pretrain/supproto-mcrn $SEED \
  $candidates)
v=$(s -d afterok:$c --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest \
  $RUNS/pretrain/supproto-mcrn/select-checkpoint/latest)
echo "${ids# } select $c verify $v"
