#!/usr/bin/env bash
# Prototypes-per-label sweep of the frozen transfer to BRAX (manifest brax-v1, label set chexpert14), on the full
# train split at seed 0: experiments/brax-transfer.sh's protossl-mcr-pila and supproto-mcr-rila (same inputs, same
# slurm/ila.sh chain) with --n-prototypes-per-label k, as experiments <arm>-ppl<k> under runs/seed0/brax/. k runs over
# powers of 2 up to 128, ProtoSSL's 14 and 146 (the most that fit: ProtoSSL MCR's bank has 2048 prototypes, SupProto
# MCR's 2058, 14 labels). Prototype models are sensitive to this number; it shows whether 14 handicaps either arm.
# Last, verify_runs checks every latest output against the inputs it recorded. Needs what brax-transfer.sh needs.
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
for k in 1 2 4 8 14 16 32 64 128 146; do
  a=$(s --gres=gpu:1 -- slurm/ila.sh brax/protossl-mcr-pila-ppl$k $SEED $PROTOSSL_MCR $BRAX --n-prototypes-per-label $k)
  b=$(s --gres=gpu:1 -- slurm/ila.sh brax/supproto-mcr-rila-ppl$k $SEED $SUPPROTO_MCR $BRAX --n-prototypes-per-label $k)
  ids+=" $k $a $b"
  dep+=":$a:$b"
  for exp in protossl-mcr-pila-ppl$k supproto-mcr-rila-ppl$k; do
    for stage in $STAGES; do latest+=" $SHARED/runs/seed$SEED/brax/$exp/$stage/latest"; done
  done
done
v=$(s -d afterok$dep --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs $latest)
echo "${ids# } verify $v"
