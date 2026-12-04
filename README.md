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

## Downstream transfer

`protossl_rad.downstream` transfers a pretrained bank (a ProtoSSL MCR export, or SupProto MCR's pushed export) to
a downstream dataset never used in pretraining, following the ECG ProtoSSL pipeline without fine-tuning (pila /
rila there; both run the same steps here):

1. activations of every prototype on the downstream training images;
2. per (prototype, label), a robust effect size of the activations on positive vs negative images (trimmed means,
   winsorized stds, negatives resampled to the positives' count, 10 repeats). Then the assignment of 14 prototypes per
   label, each prototype to at most one label, that maximizes the summed effect size;
3. a class-restricted push of the assigned prototypes onto the training images (see the push note below);
4. a logistic regression probe on the pushed prototypes' activations (L2 picked by val macro AUROC), scored on test:
   AUROC and AUPRC per label and macro, with patient-bootstrap 95% intervals.

        slurm/submit.sh --gres=gpu:1 -- slurm/downstream_frozen.sh \
            --pretrained <protossl-vit-v1 export> --pretrained-sha256 <its sha256> \
            --dataset <downstream dataset> <its root>

The job publishes `report.json`, `assigned_bank.pt` (source prototype ids per label, the assigned prototypes before
and after the push, push provenance), `probs.pt` and `features.pt` to
`/shared/gpudata/songs1/protossl-rad-shared/downstream/<job-id>/`. Downstream datasets go in
`protossl_rad.datasets.cxr.DOWNSTREAM_DATASETS` (none yet).

### Matching after a push

A pushed prototype's subprototypes all have cosine 1 to their source patches, so ProtoViT's greedy matching ties
there, and numerical noise can start the chain mid-way and strand the rest (the window only follows the last patch).
So the push (SupProto MCR's and the downstream one) renumbers each prototype's subprototypes along its patch chain, and
a pushed bank matches with a tie tolerance (1e-4: within it, the lowest-numbered subprototype wins). Each pushed
prototype then matches its source patches again. Training, and every bank that hasn't been pushed, matches exactly as
ProtoViT. Post-push exports record the tolerance (`prototype_bank.tie_tolerance`).

## Environment

uv, pinned in `pyproject.toml` / `uv.lock` (`envs/install-uv.sh` installs the pinned uv):

    uv sync --all-extras
    uv run pytest

## Jobs

`slurm/submit.sh [sbatch options...] -- <command>` runs a command at the current pushed commit, from a clean clone
with its own env under `~/protossl-rad-run/commits/<sha>/` (`PROTOSSL_RAD_RUN_ROOT`). Logs are copied to
`/shared/gpudata/songs1/protossl-rad-shared/logs/` (`PROTOSSL_RAD_SHARED_ROOT`). In the dev container, GPU work
goes through `slurm/with-gpu.sh` on a lease from `sbatch slurm/dev-gpu.sh`.
