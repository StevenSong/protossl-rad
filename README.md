# protossl-rad

ProtoSSL on radiology images. The package `protossl_rad` holds:

- `datasets`: chest X-ray datasets and the PNG image cache (`PROTOSSL_RAD_CACHE_DIR`, default `~/.cache/protossl-rad`)
- `prototypes`: ProtoViT-style prototype layers (greedy subprototype matching, prototype bank)
- `models`: a standalone DINOv2-compatible ViT and `load_pretrained` for ProtoSSL exports (`protossl-vit-v1`)
- `supproto`: SupProto (ProtoViT supervised on report labels), its training and projection
- `downstream`: prototype assignment, embeddings and the linear probe of the downstream stages
- `trainer`: the pipeline stages (below)
- `tools`: data manifests, image caching, cache checks, linear probes, prototype usage

Every run's data (images, splits, training subsets, label files) comes from a versioned data manifest on the shared
storage, see [docs/data-manifests.md](docs/data-manifests.md).

Pretraining runs in the DINOv2 fork [StevenSong/dinov2-protossl](https://github.com/StevenSong/dinov2-protossl). That
repo installs this package from GitHub at a pinned commit and exports weights in the format `protossl_rad.models` loads.
This repo also hosts the supervised prototype (SupProto) models built on those weights.

## Pipeline stages

`python -m protossl_rad.trainer --pipeline-stage <stage>` runs one stage of ProtoSSL's ECG pipeline
([StevenSong/ProtoSSL](https://github.com/StevenSong/ProtoSSL), `protossl.trainer`) on chest X-rays. Each stage reads
the previous stage's output through `--pretrained-weights`, and writes its model as `protossl_export.pth`
(`protossl-vit-v1`):

| stage | from | writes |
| --- | --- | --- |
| `learn-prototypes-supervised` | DINOv2 backbone weights, or an export with a labelled bank | the trained, latent (not projected) bank |
| `project-prototypes-supervised` | an export with a labelled bank | `projection.pt`, the projected bank |
| `learn-prototype-assignments` | any export's bank | `assignment.pt`, n prototypes per label from the bank |
| `compute-embeddings` | any export | `embeddings.pt`, image-level prototype activations on train / val / test |

The data is a data manifest and one of its label sets: `--data-manifest DIR --labels NAME`, plus `--dataset NAME
ROOT` for each of its datasets. A pretrain manifest is upstream data, a downstream one downstream data. A labelled bank is one whose prototypes belong to the data's
labels: a learn-prototypes-supervised, learn-prototype-assignments or project-prototypes-supervised export. A stage
that starts from one checks that it was labelled on the same images, label set and subsets. Downstream,
learn-prototypes-supervised starts from an assigned export: ProtoSSL's -ft arms (see "Fine-tuned transfer"). Every stage also writes `metrics.jsonl`, and
each export's `meta` records the stage's provenance: the path and sha256 of its weights and of the manifest's
provenance.json, its label set, commit and job (see "Verifying runs"). Weights that aren't an export must be the
released `dinov2_vitb14_pretrain.pth` (its sha256 is checked). `slurm/trainer.sh` runs one stage as a stage run (see "Stage runs").

### SupProto MCR

`protossl_rad.supproto` is ProtoViT trained on the pretraining manifest's binary CheXbert labels, starting from the ImageNet
DINOv2 ViT-B/14, with the same prototype bank as ProtoSSL MCR (14 labels x 147 prototypes). learn-prototypes-supervised
runs ProtoViT's warm and joint stages. project-prototypes-supervised then runs ProtoViT's push: one class-restricted
projection over the training images. ProtoViT's slots and last-layer stages are not run, because downstream trains its
own classifier on the bank.

The compute matches ProtoSSL MCR: global batch 320 (1 node, 4 GPUs x 80) for 50 epochs, split 17 warm + 33 joint as
ProtoViT's 5 + 10. The joint lr steps x0.1 halfway, after 17 joint epochs. Each image is one ProtoSSL MCR global
crop: 518 px, scale 0.5-1, RAD-DINO's CXR augmentation. The cross entropy weights each label's positives by
n_neg / n_pos.

`experiments/supproto-mcr.sh` runs both stages on one node's 4 GPUs, as stage runs of `pretrain/supproto-mcr` at seed 0.

Upstream, `metrics.jsonl` has loss terms, learning rates, bank statistics, and validation AUROC (MIMIC-CXR +
ReXGradient val) after every epoch and after the projection. `projection.pt` records the image and patches each
prototype was projected to.

### Downstream transfer

Frozen transfer of a pretrained bank to a downstream dataset never used in pretraining follows ProtoSSL's ila
experiments: pila from a ProtoSSL MCR export, rila from SupProto MCR's projected export. Both run the same stages, with
no fine-tuning:

1. learn-prototype-assignments: the activations of every prototype on the downstream training images. Then, per
   (prototype, label), a robust effect size of the activations on positive vs negative images (trimmed means,
   winsorized stds, negatives resampled to the positives' count, 10 repeats). Then the assignment of 14 prototypes
   per label (`--n-prototypes-per-label`), each prototype to at most one label, that maximizes the summed effect size
   (`ilp_effect_size`).
2. project-prototypes-supervised: a class-restricted projection of the assigned prototypes onto the training images
   (see the note below).
3. compute-embeddings: the projected prototypes' activations on train / val / test.
4. `python -m protossl_rad.tools.probe_embeddings`: a logistic regression probe (ProtoSSL's fixed C = 5e-4), scored
   on test. AUROC and AUPRC per label and macro, with patient-bootstrap 95% intervals. With `--part val` it scores val
   only, for checkpoint selection (`slurm/ila.sh --probe-val`, stage linear-probe-val); nothing is tuned on val.
   `probs.pt` keeps the scored part's logits and patients.

`slurm/ila.sh` chains them in one 1-GPU job, each a stage run, the probe's (`report.json`, `probs.pt`) named
linear-probe (`experiments/brax-transfer.sh` runs it for pila and rila on BRAX; `google-four-findings-transfer.sh`,
`vindr-transfer.sh` and `padchest-transfer.sh` on the full train splits of the image-labelled sets):

    slurm/submit.sh --gres=gpu:1 -- slurm/ila.sh [--fine-tune] <dataset>/<experiment> <seed> <protossl-vit-v1 export> \
        --data-manifest <downstream manifest> --labels <label set> --dataset <downstream dataset> <its root> \
        [--train-subset N]

On CheXchoNet and MIDRC SCCM VIRUS, whose labels depend on age and sex, `python -m
protossl_rad.tools.age_sex_baseline` probes age and sex alone on the same images, as the reference a bank has to beat
(`experiments/mcrnb-nonoverlap-val.sh`).

### Checkpoint selection

The MCRN models' released checkpoint is picked on downstream validation AUROC, as RAD-DINO did, by one rule fixed in
advance for both arms (`protossl_rad.tools.select_checkpoint`). The candidates are every 2 epochs (25). Each is read
out by frozen transfer to the overlap label sets of brax-v2, vindr-v3 and padchest-v3, on the full train splits, with
the probe on val only: pila for ProtoSSL MCRN, and SupProto's own upstream push (1 GPU each) then rila for SupProto
MCRN. The criterion labels
are those with >= 20 val positives. The score is the mean over the three label sets of each one's macro val AUROC,
smoothed over a 3-checkpoint window. The final checkpoint is kept unless the paired patient-bootstrap 95% lower bound
of (smoothed argmax - final) is > 0 (1,000 draws shared by all candidates). The stage run
`pretrain/<model>/select-checkpoint` (`slurm/select-checkpoint.sh`) writes `selection.json` and a copy of the chosen
export, which the reported runs (test, training subsets, -ft) read. `experiments/protossl-mcrn-select.sh` and
`experiments/supproto-mcrn-select.sh` run it per arm.

### Fine-tuned transfer

ProtoSSL's -ft arms (`slurm/ila.sh --fine-tune`, in `<dataset>/<experiment>-ft/`) fine-tune the assigned export (step
1 above, before its projection) on the downstream training images, then run steps 2-4 on it.
learn-prototypes-supervised on downstream data trains backbone and bank with SupProto's losses and ProtoViT's joint
stage (its lrs, the last layer fixed at its class connections), on ProtoSSL's fine-tuning schedule: the lrs x0.1 after
3 epochs without a lower validation loss (the summed training loss on val), stopping after 10 such epochs (at most
1000), and the epoch of the lowest validation loss is the stage's export (`selected_epoch` in its meta). The backbone
trains with ProtoViT's stochastic depth 0.1 (`--drop-path-rate`); SupProto MCR trained without. Same crop and
augmentation as SupProto MCR, batch 80 on the job's GPU. `experiments/mcr-transfer.sh` runs pila, rila and both
-ft arms on every downstream label set, on the full train split and each training subset.

Downstream datasets go in
`protossl_rad.datasets.cxr.DOWNSTREAM_DATASETS` (BRAX, ChestX-ray14 with Google's expert labels, VinDr-CXR,
PadChest, CheXchoNet, MIDRC SCCM VIRUS, COVID-19-NY-SBU), each with a data manifest recipe (docs/data-manifests.md).

### Matching after a projection

A projected prototype's subprototypes all have cosine 1 to their source patches, so ProtoViT's greedy matching ties
there. Numerical noise can then start the chain mid-way and strand the rest (the window only follows the last patch).
So the projection (upstream and downstream) renumbers each prototype's subprototypes along its patch chain. A projected
bank also matches with a tie tolerance: 1e-4, within which the lowest-numbered subprototype wins. Each projected
prototype then matches its source patches again. Training, and every bank that hasn't been projected, matches exactly
as ProtoViT. Projected exports record the tolerance (`prototype_bank.tie_tolerance`). Exports from before the stage
names record `pushed` instead of `projected`; the trainer reads both.

## Environment

uv, pinned in `pyproject.toml` / `uv.lock` (`envs/install-uv.sh` installs the pinned uv):

    uv sync --all-extras
    uv run pytest

## Jobs

Cluster runs are submitted by the scripts in `experiments/`, one per experiment, run from a host with the Slurm
client: `experiments/<name>.sh` submits the experiment's jobs, chained by Slurm dependencies, and prints their ids.
Each script states the experiment at its top and sets every input by its full path: datasets, data manifests, the
exports it starts from, and later stages' inputs as earlier stages' latest runs (`.../<stage>/latest/...`). Its last
job verifies the chain (below). Commit and push a script before running it, so the jobs run the commit that records it.
Published outputs are read-only, as are data manifests.

### Stage runs

As ProtoSSL's ECG archive, each stage's outputs live under
`/shared/gpudata/songs1/protossl-rad-shared/runs/` (`PROTOSSL_RAD_SHARED_ROOT`):

    seed<seed>/<dataset>/<experiment>/<stage>/
        v<N>-<job-id>/            one run: its outputs and run.json
        latest -> v<N>-<job-id>   the last run that finished

`<dataset>` is `pretrain` (the pretraining manifest) or a downstream dataset, a training subset as a suffix
(`brax-256`); `<experiment>` e.g. `supproto-mcr`, `protossl-mcr-pila`. `slurm/trainer.sh <dataset>/<experiment> <seed>
...` and `slurm/ila.sh` run each stage through `protossl_rad.tools.stage_runs`. A stage only prints SKIP when its latest
run has the same options (parsed, defaults filled in), its inputs (weights or embeddings, the manifest's
provenance.json) still have the recorded sha256, and the code is the same: the git objects of `protossl_rad/`,
`pyproject.toml` and `uv.lock` at the job's commit. So an experiment script can be submitted again, and only what
changed runs; a change to the package or its locked dependencies runs every stage again, one to docs, experiments or
slurm scripts doesn't. Otherwise the stage runs in node-local `~/protossl-rad-run/staging/<job-id>/`, and everything it
writes is published, read-only, to the next version `v<N+1>-<job-id>/`, also when it fails. Only a run that succeeds
gets `run.json` (options, inputs and outputs with sha256, commit, code, job) and moves `latest`. Later stages read
`latest/`, so when a stage runs again, every stage after it runs again too on the next submission. Outputs of the layout
before stage runs (`train/<job-id>/`) and the label sets the data manifests replaced are in `archive/`. Stages of other
repos (dinov2-protossl's ProtoSSL MCR) use the same records through `stage_runs.begin_resolved`, with their own options
and code fingerprint, under their own root.

### Verifying runs

Inputs are given by path; each stage records what it read, with sha256, in its outputs (an export's `meta`,
`embeddings.pt`'s `meta`, a probe's `report.json`). `python -m protossl_rad.tools.verify_runs <run dirs>` then checks
every output in them: each recorded input must be one of the given outputs (found by sha256, also when the stage read a
node-local copy) or still at its path with that sha256 (the chain's starting points), and each data manifest must still
have the recorded provenance.json sha256, with data.csv and the used label set's files (if any) matching it. Checking
every output's direct inputs checks the chain end to end. An input read through a `latest/` that has moved on since
fails; to verify an older version, give the version dirs it read too. It needs no GPU and runs as a job or in the dev
container.

`slurm/submit.sh [sbatch options...] -- <command>` runs a command at the current pushed commit, from a clean clone
with its own env under `~/protossl-rad-run/commits/<sha>/` (`PROTOSSL_RAD_RUN_ROOT`). Logs are copied to
`/shared/gpudata/songs1/protossl-rad-shared/logs/` (`PROTOSSL_RAD_SHARED_ROOT`). In the dev container, GPU work
goes through `slurm/with-gpu.sh` on a lease from `sbatch slurm/dev-gpu.sh`.
