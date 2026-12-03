# Label sets

A label set fixes the images and report labels of a pretraining run. Both MCR arms use the same one:

- **ProtoSSL MCR** is DINOv2 with a prototype bank, trained in dinov2-protossl. It uses only the label set's images.
- **SupProto MCR** is ProtoViT trained on the labels, in this repo. It uses the images and the labels.

So the two runs differ only in their objective.

A label set is a directory under `/shared/gpudata/songs1/protossl-rad-shared/label-sets/<name>/`. Once built, it
is never changed. A new derivation gets a new name (`mcr-v2`, ...).

```
export/<dataset>/<section>/chexbert14/labels.csv      copy of the upstream report labels
export/<dataset>/<section>/chexbert14/manifest.json   upstream provenance of that file
images.csv                                            image manifest: dataset, image_id, study_id, split
provenance.json                                       inputs, code version, rules, counts, checksums
```

`<dataset>` uses the upstream names (`mimic`, `rexgradient`, `chexpertplus`). `<section>` is `findings` or
`impression`. The files contain MIMIC-CXR-derived data, so the MIMIC DUA applies: never copy them to a public
repo or an external service.

## Derivation

### 1. Report labels (upstream, LaB-RAG)

These are per-study CheXbert labels of the report text, produced by the LaB-RAG project:
- repo [uc-cdis/label-boosted-RAG-for-RRG](https://github.com/uc-cdis/label-boosted-RAG-for-RRG), branch
  `revision`
- labeller code in `src/labrag/labelers/` (CheXbert: `chexbert.py`), stage `src/labrag/stages/labels.py`
- export at `/shared/gpudata/songs1/labrag-shared/labels/<dataset>/<section>/<labeler>/`

The `chexbert14` labeller is off-the-shelf CheXbert (Smit et al. 2020), using the authors' code, checkpoint and
output coding:

| value | meaning |
|---|---|
| 1 | positive |
| 0 | negative |
| -1 | uncertain |
| blank | not mentioned |

No Finding is only ever 1 or blank.

Each upstream `manifest.json` records:
- the hashes of the source files it read
- the CheXbert and BERT weights, with sha256 and HF revision
- the CheXbert code commit
- the LaB-RAG commit: `5487ece` for the `chexbert14` files used here, which is public and on `revision`
- package versions

That is enough to re-run the upstream stage. The export also has rule-based `devices` and `incidentals` labels
(LaB-RAG commit `a9b72a2`), which MCR doesn't use.

Upstream only includes a study in a section's file if the study has at least one usable frontal image (PA/AP) and a
non-empty section. For MIMIC, images with no ViewPosition don't count as frontal. The 54 MIMIC reports covered by
the official parser's custom rules have no sections, and one corrupt CheXpert+ image removes its study. The section
text comes from:
- **MIMIC-CXR:** the official MIT-LCP `section_parser.py`, taking the last section of each name.
- **ReXGradient:** the `Findings` and `Impression` fields of the release metadata JSON.
- **CheXpert+:** `section_findings` and `section_impression` of the release CSV, taken from the study's preferred
  frontal image row. Parser debris such as `,` `.` `/` `;` `and` counts as empty.

Study ids are formatted as follows:

| dataset | study id |
|---|---|
| MIMIC-CXR | study id without the `s` prefix |
| ReXGradient | key of the metadata JSON |
| CheXpert+ | `patientNNNNN_studyN` |

Upstream also ships a `findings+impression` section, but it only covers studies that have **both** sections. On
CheXpert+ that is about a quarter of the studies. So it isn't used here.

### 2. Combined labels (this repo, `protossl_rad.datasets.cxr._report_labels`)

The findings and impression files are combined over every study that has **either** section:
- For each label, the first of positive, uncertain, negative stated in any section wins. Otherwise the label is
  blank.
- No Finding is cleared wherever another label, other than Support Devices, is positive.

This is upstream's own combination rule. It reproduces upstream's `findings+impression` labels exactly wherever both
sections exist.

The training targets are binary: positive → 1; negative, uncertain and not mentioned → 0.

One consequence of the No Finding rule: in about 2% of studies, one section reads normal while the other hedges a
finding. Those studies keep No Finding = 1, and the hedged finding becomes 0. Almost all of them are in train:

| | train | val | test |
|---|---|---|---|
| MIMIC-CXR | 4,081 | 25 | 40 |
| ReXGradient | 1,308 | 85 | 95 |
| CheXpert+ | 342 | — | 1 |

This was kept deliberately. On MIMIC test, though, these studies are 15% of the No Finding images.

### 3. Images (this repo, `protossl_rad.tools.build_label_set`)

A dataset's images are included if they are:
- in the official release splits (CheXpert+ `valid` is our test split; CheXpert+ has no val split)
- frontal (`PRETRAIN_VIEWS`)
- at least 518 px on the short edge (`PRETRAIN_MIN_SHORT_EDGE`; this only removes ReXGradient images)
- from a study with a combined report label

Each image takes its study's labels.

Counts for `mcr-v1`:

| dataset | train | val | test |
|---|---|---|---|
| CheXpert+ | 190,735 of 190,851 | — | 202 of 202 |
| MIMIC-CXR | 227,468 of 237,983 | 1,880 of 1,959 | 3,082 of 3,403 |
| ReXGradient | 72,853 of 72,854 | 5,185 of 5,185 | 5,220 of 5,220 |

Most of the MIMIC drop is reports with neither section.

## Building and verifying

`build_label_set build` does the following:
1. Copies each dataset's upstream section files and checks each copy against its manifest.
2. Derives `images.csv` from the copy (not from the upstream share).
3. Writes `provenance.json`.
4. Makes the files read-only and publishes the directory with a single rename.

It refuses to overwrite an existing label set, and refuses to run from a checkout that isn't clean. Run it as a job
so the recorded commit is the code that ran. On nvl03, the dataset metadata cache already exists, and the label
tables it caches are carried to the other nodes by the cache rsync:

    slurm/submit.sh --cpus-per-task=16 --nodelist=kg35-nvl03 -- python -m protossl_rad.tools.build_label_set build \
        --out /shared/gpudata/songs1/protossl-rad-shared/label-sets/mcr-v1 \
        --dataset chexpertplus /opt/gpudata/cxr/chexpertplus \
        --dataset mimic-cxr /opt/gpudata/cxr/mimic-cxr \
        --dataset rexgradient /opt/gpudata/cxr/rexgradient \
        --report-labels chexpertplus /shared/gpudata/songs1/labrag-shared/labels/chexpertplus \
        --report-labels mimic-cxr /shared/gpudata/songs1/labrag-shared/labels/mimic \
        --report-labels rexgradient /shared/gpudata/songs1/labrag-shared/labels/rexgradient

`build_label_set verify <label set> --dataset ...` checks a label set from any later commit. It:
- checks every file against `provenance.json`
- checks the source datasets' metadata tables against the recorded sha256s
- re-derives `images.csv` and the combined labels from the copied export, and compares checksums

## Using a label set

```python
from protossl_rad.datasets.cxr import make_pretrain_dataset, open_label_set

label_set = open_label_set(path, images_sha256=sha)  # path + sha256 come from the run's config
common = dict(dataset_paths=dataset_paths, image_manifest=label_set.image_manifest)
images_only = make_pretrain_dataset(**common)  # ProtoSSL MCR
labelled = make_pretrain_dataset(**common, report_labels_paths=label_set.report_labels_paths)  # SupProto MCR
```

A dataset given a manifest keeps exactly its images. It raises an error if another filter (views, size, labels)
would drop a listed image, or if the manifest disagrees with the metadata on an image's study or split. Record the
label set path and the `images.csv` sha256 in the run's metadata and its exported weights.

## Caveats

- These are report labels, so they carry the usual CheXbert errors. They also reflect reporting conventions and
  clinical context, not only the image. Prefer image-grounded labels (e.g. VinDr-CXR, the CheXpert radiologist
  val/test sets) for evaluation.
- Upstream also has image-based *predicted* labels for the same label set, from a RAD-DINO classifier fine-tuned on
  these labels. Those are model outputs and aren't used here.
