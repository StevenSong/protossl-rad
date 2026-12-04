# protossl-rad

ProtoSSL on radiology images. The package `protossl_rad` holds:

- `datasets`: chest X-ray datasets and the PNG image cache (`PROTOSSL_RAD_CACHE_DIR`, default `~/.cache/protossl-rad`)
- `prototypes`: ProtoViT-style prototype layers (greedy subprototype matching, prototype bank)
- `models`: a standalone DINOv2-compatible ViT and `load_pretrained` for ProtoSSL exports (`protossl-vit-v1`)
- `tools`: image caching, cache checks, label sets, linear probes, prototype usage

The pretraining images and report labels come from versioned label sets on the shared storage, see
[docs/label-sets.md](docs/label-sets.md).

Pretraining runs in the DINOv2 fork [StevenSong/dinov2-protossl](https://github.com/StevenSong/dinov2-protossl). That
repo installs this package from GitHub at a pinned commit and exports weights in the format `protossl_rad.models` loads.
This repo also hosts the supervised prototype (SupProto) models built on those weights.

## SupProto MCR

`protossl_rad.supproto` is ProtoViT trained on a label set's binary CheXbert labels, from the ImageNet DINOv2
ViT-B/14, with the same prototype bank as ProtoSSL MCR (14 labels x 147 prototypes). It runs ProtoViT's warm and
joint stages, then one class-restricted push over the training images. ProtoViT's slots and last-layer stages are
not run, because downstream trains its own classifier on the bank.

The compute matches ProtoSSL MCR: global batch 320 (1 node, 4 GPUs x 80) for 50 epochs, split 17 warm + 33 joint as
ProtoViT's 5 + 10. The joint lr steps x0.1 halfway, after 17 joint epochs. Each image is one ProtoSSL MCR global
crop: 518 px, scale 0.5-1, RAD-DINO's CXR augmentation. The cross entropy weights each label's positives by
n_neg / n_pos.

    slurm/submit.sh -N1 --ntasks-per-node=4 --gres=gpu:4 -- slurm/train_supproto.sh \
        --label-set /shared/gpudata/songs1/protossl-rad-shared/label-sets/mcr-v1 \
        --label-set-sha256 a3a862eb3af1647b0a0de0a631ab246b17d105207310d88a178b4174b5c61820 \
        --dataset chexpertplus /opt/gpudata/cxr/chexpertplus \
        --dataset mimic-cxr /opt/gpudata/cxr/mimic-cxr \
        --dataset rexgradient /opt/gpudata/cxr/rexgradient \
        --pretrained /opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth \
        --pretrained-sha256 0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73

The job publishes the following to `/shared/gpudata/songs1/protossl-rad-shared/train/<job-id>/`:
- `protossl_export_prepush.pth` and `protossl_export_push.pth`: `protossl-vit-v1` exports of the bank before and
  after the push. `meta` holds `objective`, `label_names`, `n_prototypes_per_label` and the run's provenance.
- `push.pt`: the image and patches each prototype was pushed to.
- `metrics.jsonl`: loss terms, learning rates, bank statistics, and validation AUROC (MIMIC-CXR + ReXGradient val)
  after every epoch and after the push.

## Environment

uv, pinned in `pyproject.toml` / `uv.lock` (`envs/install-uv.sh` installs the pinned uv):

    uv sync --all-extras
    uv run pytest

## Jobs

`slurm/submit.sh [sbatch options...] -- <command>` runs a command at the current pushed commit, from a clean clone
with its own env under `~/protossl-rad-run/commits/<sha>/` (`PROTOSSL_RAD_RUN_ROOT`). Logs are copied to
`/shared/gpudata/songs1/protossl-rad-shared/logs/` (`PROTOSSL_RAD_SHARED_ROOT`). In the dev container, GPU work
goes through `slurm/with-gpu.sh` on a lease from `sbatch slurm/dev-gpu.sh`.
