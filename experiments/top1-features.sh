#!/usr/bin/env bash
# Dev diagnostic, branch dev/top1-features (not a stage run): PadChest (padchest-v3) and VinDr (vindr-v3) features of
# ProtoSSL MCR v2-31982, PCLR MCR v1-32212, SupProto MCR (latent v1-31564 + push v1-31735) and the 12-14 usage-screen
# arms (projector / usage-0.1 / usage-1 at 9,209; projector / usage-1 at 24,559), for the top-1 prototype,
# interaction and readout tests (slicing vs salience). One 1-GPU job (default 72 CPUs: the data loaders decode VinDr
# DICOMs); dev/top1_features.py stages on node-local disk and publishes each file once at the end to
# /shared/gpudata/songs1/protossl-rad-shared/dev/2026-12-21-top1-features/ (meta-<job>.json: commit, export sha256s).
set -euo pipefail
cd "$(dirname "$0")/.."
slurm/submit.sh --parsable --gres=gpu:1 --mem=128G -- python dev/top1_features.py
