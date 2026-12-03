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

## Environment

uv, pinned in `pyproject.toml` / `uv.lock` (`envs/install-uv.sh` installs the pinned uv):

    uv sync --all-extras
    uv run pytest

## Jobs

`slurm/submit.sh [sbatch options...] -- <command>` runs a command at the current pushed commit, from a clean clone
with its own env under `~/protossl-rad-run/commits/<sha>/` (`PROTOSSL_RAD_RUN_ROOT`). Logs are copied to
`/shared/gpudata/songs1/protossl-rad-shared/logs/` (`PROTOSSL_RAD_SHARED_ROOT`). In the dev container, GPU work
goes through `slurm/with-gpu.sh` on a lease from `sbatch slurm/dev-gpu.sh`.
