#!/usr/bin/env bash
# Frozen transfer of both pretrained banks to BRAX (manifest brax-v1, label set chexpert14), ProtoSSL's ila
# experiments at seed 0: protossl-mcr-pila from ProtoSSL MCR's export (dinov2-protossl's learn-prototypes stage, its
# latest run under protossl-dino-shared/runs/), supproto-mcr-rila from SupProto MCR's projected bank
# (experiments/supproto-mcr.sh's latest projection). Each is one 1-GPU slurm/ila.sh job per training set
# (learn-prototype-assignments, 14 per label -> project-prototypes-supervised -> compute-embeddings -> linear-probe,
# each a stage run, skipped if its latest run has the same options, inputs and code): the full train split
# (runs/seed0/brax/) and ProtoSSL's nested data subsets 4096 ... 256 (runs/seed0/brax-<n>/), with val and test whole
# in every job (brax-v1's subset 8192 is left out: on a log-2 axis it's next to the full 9,574). Last, verify_runs
# checks every latest output against the inputs it recorded. Needs brax-v1 (experiments/data-manifests.sh), ProtoSSL
# MCR's export and SupProto MCR's projection. Check each projection's source_reproduced (the tie tolerance under bf16)
# in its metrics.jsonl.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-rad-shared
DINO_SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
PROTOSSL_MCR=$DINO_SHARED/runs/seed$SEED/pretrain/protossl-mcr/learn-prototypes/latest/protossl_export.pth
SUPPROTO_MCR=$SHARED/runs/seed$SEED/pretrain/supproto-mcr/project-prototypes-supervised/latest/protossl_export.pth
BRAX="--data-manifest $SHARED/data-manifests/brax-v1 --labels chexpert14 --dataset brax /opt/gpudata/cxr/brax"
STAGES="learn-prototype-assignments project-prototypes-supervised compute-embeddings linear-probe"
[ -d $SHARED/data-manifests/brax-v1 ] ||
  { echo "brax-v1 isn't built: run experiments/data-manifests.sh first" >&2; exit 1; }
[ -f $PROTOSSL_MCR ] || { echo "no ProtoSSL MCR export: dinov2-protossl's learn-prototypes hasn't run" >&2; exit 1; }
[ -f $SUPPROTO_MCR ] || { echo "no SupProto MCR projection: run experiments/supproto-mcr.sh first" >&2; exit 1; }

ids="" dep="" latest=""
for n in full 4096 2048 1024 512 256; do
  data=brax subset=""
  [ $n = full ] || { data=brax-$n; subset="--train-subset $n"; }
  a=$(s --gres=gpu:1 -- slurm/ila.sh $data/protossl-mcr-pila $SEED $PROTOSSL_MCR $BRAX $subset)
  b=$(s --gres=gpu:1 -- slurm/ila.sh $data/supproto-mcr-rila $SEED $SUPPROTO_MCR $BRAX $subset)
  ids+=" $n $a $b"
  dep+=":$a:$b"
  for exp in protossl-mcr-pila supproto-mcr-rila; do
    for stage in $STAGES; do latest+=" $SHARED/runs/seed$SEED/$data/$exp/$stage/latest"; done
  done
done
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest)
echo "${ids# } verify $v"
