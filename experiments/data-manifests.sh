#!/usr/bin/env bash
# The data manifests the experiments read, each built at this commit and then re-derived by a verify job: mcr-v2
# (recipe pretrain: CheXpert+, MIMIC-CXR and ReXGradient with LaB-RAG's CheXbert report labels), brax-v1 (recipe
# brax), google-four-findings-v2 (ChestX-ray14 with Google's expert labels, linked in at derived/nih-google-labels),
# vindr-v2 (VinDr-CXR) and padchest-v2 (PadChest's physician-labelled images); the v2s are the v1s' images, splits
# and labels plus ProtoSSL's nested training subsets (the v1s stay as built, from 99051ad). mcrn-v1 (recipe
# pretrain-nih) is mcr-v2's images plus every NIH ChestX-ray14 image (all train, as in RAD-DINO), for the MCRN arms;
# its one label set intersection10 is the CheXbert labels NIH's own labels cover. brax-v2, vindr-v3 and padchest-v3,
# for the MCRN models, are brax-v1's, vindr-v2's and padchest-v2's images, splits and subsets with the label sets
# <dataset>-overlap / <dataset>-non-overlap redefined against intersection10 (No Finding dropped; BRAX split in two);
# their data.csv must be byte-identical to the older one's. vindr-v4 and padchest-v4 are the v3s (data.csv
# byte-identical again) plus the label set <dataset>, the union of the two. mcrnb-v1 (recipe pretrain-nih-brax,
# dataset MCRNB) is
# mcrn-v1's datasets plus every BRAX image (all train, BRAX leaves downstream), every view (frontal, lateral, other)
# in every split, the report filter kept; label set intersection10 with BRAX's spreadsheet labels per study.
# mcrnb-frontal-v1 (recipe pretrain-nih-brax-frontal) is mcrnb-v1's images tagged frontal, in every split (lateral and
# other left out, BRAX's untagged images included), for a frontal-only MCRNB round. mcr-v2, mcrn-v1 and mcrnb-v1 were
# pinned to kg35-nvl03 when only it had CheXpert+'s and ReXGradient's parsed metadata cached; every node has it now
# (and a node without it builds it, slowly), so mcrnb-frontal-v1 isn't pinned. chexchonet-v1 (CheXchoNet, echo
# labels) and midrc-sccm-virus-v1 (MIDRC SCCM VIRUS, comorbidities of its case form) are the semantically
# non-overlapping pair. vindr-v5, padchest-v5, chexchonet-v2 and midrc-sccm-virus-v2 are vindr-v4's, padchest-v4's,
# chexchonet-v1's and midrc-sccm-virus-v1's splits with the first image of each patient in val and test and of each
# study in train, and every label whose test AUROC has a 95% CI within +-.10 (vindr-v5's data.csv is byte-identical to
# v4's); covid-19-ny-sbu-v1 (COVID-19-NY-SBU, chart comorbidities) has the same rules. A manifest is never
# overwritten: one that exists is skipped, so this only submits the ones not built yet.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
M="python -m protossl_rad.tools.build_data_manifest"
OUT=/shared/gpudata/songs1/protossl-rad-shared/data-manifests
LABELS=/shared/gpudata/songs1/labrag-shared/labels
CXR=/opt/gpudata/cxr
PRETRAIN="--dataset chexpertplus $CXR/chexpertplus --dataset mimic-cxr $CXR/mimic-cxr
  --dataset rexgradient $CXR/rexgradient"
REPORT_LABELS="--report-labels chexpertplus $LABELS/chexpertplus --report-labels mimic-cxr $LABELS/mimic
  --report-labels rexgradient $LABELS/rexgradient"

ids=""
manifest() { # name, recipe, build-only options, data options (both jobs), sbatch options
  local name=$1 recipe=$2 build=$3 data=$4 b v
  shift 4
  [ -d $OUT/$name ] && { echo "$name exists, skipped" >&2; return; }
  b=$(s "$@" --cpus-per-task=16 --mem=64G -- $M build --recipe $recipe --out $OUT/$name $build $data)
  v=$(s -d afterok:$b "$@" --cpus-per-task=16 --mem=64G -- $M verify $OUT/$name $data)
  ids+=" $name $b $v"
}
manifest mcr-v2 pretrain "$REPORT_LABELS" "$PRETRAIN" -w kg35-nvl03
manifest mcrn-v1 pretrain-nih "$REPORT_LABELS" "$PRETRAIN --dataset chestx-ray14 $CXR/chestx-ray14" -w kg35-nvl03
manifest mcrnb-v1 pretrain-nih-brax "$REPORT_LABELS" \
  "$PRETRAIN --dataset chestx-ray14 $CXR/chestx-ray14 --dataset brax $CXR/brax" -w kg35-nvl03
manifest mcrnb-frontal-v1 pretrain-nih-brax-frontal "$REPORT_LABELS" \
  "$PRETRAIN --dataset chestx-ray14 $CXR/chestx-ray14 --dataset brax $CXR/brax"
manifest brax-v1 brax "" "--dataset brax $CXR/brax"
manifest google-four-findings-v2 google-four-findings "" "--dataset chestx-ray14 $CXR/chestx-ray14"
manifest vindr-v2 vindr "" "--dataset vindr-cxr $CXR/vindr-cxr"
manifest padchest-v2 padchest "" "--dataset padchest $CXR/padchest"
manifest brax-v2 brax "" "--dataset brax $CXR/brax"
manifest vindr-v3 vindr "" "--dataset vindr-cxr $CXR/vindr-cxr"
manifest padchest-v3 padchest "" "--dataset padchest $CXR/padchest"
manifest vindr-v4 vindr "" "--dataset vindr-cxr $CXR/vindr-cxr"
manifest padchest-v4 padchest "" "--dataset padchest $CXR/padchest"
manifest chexchonet-v1 chexchonet "" "--dataset chexchonet $CXR/chexchonet"
manifest midrc-sccm-virus-v1 midrc-sccm-virus "" "--dataset midrc-sccm-virus $CXR/midrc-sccm-virus"
manifest vindr-v5 vindr "" "--dataset vindr-cxr $CXR/vindr-cxr"
manifest padchest-v5 padchest "" "--dataset padchest $CXR/padchest"
manifest chexchonet-v2 chexchonet "" "--dataset chexchonet $CXR/chexchonet"
manifest midrc-sccm-virus-v2 midrc-sccm-virus "" "--dataset midrc-sccm-virus $CXR/midrc-sccm-virus"
# only kg35-nvl03 has the dataset so far
manifest covid-19-ny-sbu-v1 covid-19-ny-sbu "" "--dataset covid-19-ny-sbu $CXR/covid-19-ny-sbu" -w kg35-nvl03
echo "${ids# }"
