# Data manifests

A data manifest fixes a run's data: its images, their patients, studies and splits, the nested training subsets, and
the files that hold the labels. Runs read only the manifest, the label files of the label set they use, and the image
files. They never read the rest of a source dataset's metadata. So a manifest gives the same data under any later code
or library version.

Every pipeline uses manifests:

- **ProtoSSL MCR** (DINOv2 with a prototype bank, trained in dinov2-protossl) uses the pretraining manifest's images
  and no labels.
- **SupProto MCR** (ProtoViT trained on the labels, this repo) uses the same manifest's images and its CheXbert label
  set.
- **Downstream transfer** (pila, rila) uses one manifest per downstream dataset, with its split, training subsets and
  labels.

The two MCR arms see the same images, so they differ only in their objective. The MCRN arms (ProtoSSL MCRN and
SupProto MCRN) do the same on `mcrn-v1`: mcr-v2's images plus NIH ChestX-ray14, with SupProto MCRN on the label set
`intersection10`. The MCRNB arms use `mcrnb-v1`: mcrn-v1's datasets plus BRAX, with every view, on the same label
set. `mcrnb-frontal-v1` is mcrnb-v1's images tagged frontal, for a frontal-only MCRNB round.

A manifest is a directory under `/shared/gpudata/songs1/protossl-rad-shared/data-manifests/<name>/`. Once built, it
is never changed. A new derivation gets a new name (`mcr-v3`, `brax-v2`, ...).

```
data.csv          one row per image (columns below), sorted by dataset and image_id
sources/...       inputs that aren't part of a dataset release, e.g. the LaB-RAG report label export
provenance.json   role, recipe, label sets, rules, inputs, code version, counts, checksums of every other file
```

Release files (a dataset's metadata tables, a label spreadsheet that ships with the dataset) are never copied. The
manifest records their sha256, and whoever reads one checks it. Files in `sources/` can contain MIMIC-CXR-derived
data, so the MIMIC DUA applies: never copy them to a public repo or an external service.

## data.csv

| column | meaning |
|---|---|
| `dataset` | the dataset's name (`mimic-cxr`, `rexgradient`, `chexpertplus`, `chestx-ray14`, `brax`, `vindr-cxr`, `padchest`, `chexchonet`, `midrc-sccm-virus`, `covid-19-ny-sbu`), also its image cache directory |
| `image_id`, `patient_id`, `study_id` | ids, as the dataset's loader parses them from its release |
| `split` | `train`, `val` or `test` |
| `view_raw`, `view` | the release's view and its canonical view (`frontal`, `lateral`, `other`) |
| `rel_path` | the image file, relative to the dataset root the run is given |
| `width`, `height` | the source image's size in pixels, before cache downsampling |
| `train_subset` | the smallest nested training subset the image is in; blank outside train and in no subset |

`--train-subset N` selects the training images with `train_subset <= N`. The subsets nest, so subset 256 is inside
subset 512, and so on.

## Label sets

The labels stay raw, as their source codes them. The code at the run's commit reads and encodes them. Each label set is
a named entry in `provenance.json`'s `label_sets`:

| field | meaning |
|---|---|
| `label_names` | the labels, in order |
| `key` | the `data.csv` column the label rows are keyed by (`study_id`, `image_id` or `patient_id`) |
| `coding` | the raw values; `chexbert` is 1 positive, 0 negative, -1 uncertain, blank not mentioned; `binary` is 1 positive, 0 negative |
| `encoding` | the rule from raw values to targets, e.g. `chexbert-uncertain-negative` (positive → 1, else 0), `binary` (1 → 1, 0 → 0, blank → unknown) |
| `datasets` | per dataset: `root` (`manifest`, `dataset` or `release`), `release` (root `release` only), `path`, `reader`, `reader_args`, `files` (path → sha256) |

Readers and encodings are named functions in `protossl_rad.datasets.cxr._manifest_labels`. An encoding's name is a
fixed rule: changing what an encoding does needs a new name, and a test pins each rule's mapping. A label set covers
every image of its manifest, and the build fails otherwise.

Labels published apart from a dataset's images, e.g. Google's expert labels of ChestX-ray14 images, are linked into
the dataset root under `derived/` (a symlink, made once on the host), so a label set reads them relative to the
dataset root like the dataset's own files. They are not copied either: their sha256 is checked.

One manifest can have several label sets over the same images. The two PadChest label variants, for example, are two
label sets of one manifest.

## Recipes

`build_data_manifest build --recipe <recipe>` derives a manifest from the source datasets:

| recipe | role | images | label sets |
|---|---|---|---|
| `pretrain` | pretrain | CheXpert+, MIMIC-CXR, ReXGradient: official splits, frontal, short edge ≥ 518 px, studies with a report label | `chexbert14`: the LaB-RAG report label export, copied to `sources/` |
| `pretrain-nih` | pretrain | `pretrain`'s images plus every frontal ChestX-ray14 image with short edge ≥ 518 px, all in train | `intersection10`: the 10 CheXbert labels ChestX-ray14's own labels cover; LaB-RAG's export for the three, ChestX-ray14's `Finding Labels` mapped onto them |
| `pretrain-nih-brax` | pretrain | `pretrain-nih`'s datasets plus every BRAX image of its spreadsheet, all in train; every view (frontal, lateral, other) in every split, short edge ≥ 518 px, long / short edge ≤ 5, studies with a report label | `intersection10`, BRAX's labels its spreadsheet's CheXpert labeller labels per study |
| `pretrain-nih-brax-frontal` | pretrain | `pretrain-nih-brax`'s images tagged frontal, in every split: lateral and other left out | `intersection10`, as `pretrain-nih-brax` |
| `brax` | downstream | BRAX: frontal, short edge ≥ 518 px; ProtoSSL's stratified patient split and nested training subsets over exactly these images | `brax-overlap`, `brax-non-overlap`, `brax` (both): the release spreadsheet's labels |
| `vindr` | downstream | VinDr-CXR: every labelled image; test = the official test set, the official training images split into train and val; nested training subsets | `vindr-overlap`, `vindr-non-overlap`, `vindr` (both): the radiologists' image labels |
| `padchest` | downstream | PadChest: physician-labelled, frontal, short edge ≥ 518 px; ProtoSSL's stratified patient split and nested training subsets | `padchest-overlap`, `padchest-non-overlap`, `padchest` (both): the release table's labels |
| `chexchonet` | downstream | CheXchoNet: every image but 15 blank ones, 224 × 224 px as released; ProtoSSL's stratified patient split and nested training subsets | `chexchonet`: the release's echo labels SLVH and DLV |
| `midrc-sccm-virus` | downstream | MIDRC Open-A1_SCCM_VIRUS: adults, frontal, short edge ≥ 518 px; ProtoSSL's stratified split by case and nested training subsets | `midrc-sccm-virus`: 14 comorbidities of the registry's case form |
| `google-four-findings` | downstream | ChestX-ray14: the images of Google's expert labels; test = Google's test set, Google's validation patients split into train and val; nested training subsets | `google-four-findings`: Google's adjudicated labels (`derived/nih-google-labels`) |

A pretrain manifest lists only pretraining datasets, and a downstream one only downstream datasets
(`PRETRAIN_DATASETS`, `DOWNSTREAM_DATASETS`). ChestX-ray14 and BRAX are in both: ChestX-ray14 joined pretraining with
`pretrain-nih` and BRAX with `pretrain-nih-brax`, so their downstream manifests (`google-four-findings`, `brax`) are
only for models pretrained without them. Nothing checks this at transfer time, so the transfer scripts of models
pretrained on them must leave them out.

### pretrain: report labels (upstream, LaB-RAG)

These are per-study CheXbert labels of the report text, produced by the LaB-RAG project:

- repo [uc-cdis/label-boosted-RAG-for-RRG](https://github.com/uc-cdis/label-boosted-RAG-for-RRG), branch
  `revision`
- labeller code in `src/labrag/labelers/` (CheXbert: `chexbert.py`), stage `src/labrag/stages/labels.py`
- export at `/shared/gpudata/songs1/labrag-shared/labels/<dataset>/<section>/<labeler>/`

The `chexbert14` labeller is off-the-shelf CheXbert (Smit et al. 2020), using the authors' code, checkpoint and output
coding. No Finding is only ever 1 or blank. Each upstream `manifest.json` records the hashes of the source files it
read, the CheXbert and BERT weights (sha256 and HF revision), the CheXbert code commit, the LaB-RAG commit (`5487ece`,
public, on `revision`) and package versions. That is enough to re-run the upstream stage.

Upstream only includes a study in a section's file if the study has at least one usable frontal image (PA/AP) and a
non-empty section. For MIMIC, images with no ViewPosition don't count as frontal. The 54 MIMIC reports covered by the
official parser's custom rules have no sections, and one corrupt CheXpert+ image removes its study. The section text
comes from:

- **MIMIC-CXR:** the official MIT-LCP `section_parser.py`, taking the last section of each name.
- **ReXGradient:** the `Findings` and `Impression` fields of the release metadata JSON.
- **CheXpert+:** `section_findings` and `section_impression` of the release CSV, taken from the study's preferred
  frontal image row. Parser debris such as `,` `.` `/` `;` `and` counts as empty.

Upstream also ships a `findings+impression` section, but it only covers studies that have both sections (about a
quarter of the CheXpert+ studies), so it isn't used.

### pretrain: combining the sections (reader `labrag-report-labels`)

The findings and impression files are combined over every study that has either section
(`protossl_rad.datasets.cxr._report_labels`):

- For each label, the first of positive, uncertain, negative stated in any section wins. Otherwise the label is
  blank.
- No Finding is cleared wherever another label, other than Support Devices, is positive.

This is upstream's own combination rule. It reproduces upstream's `findings+impression` labels exactly wherever both
sections exist. The encoding `chexbert-uncertain-negative` then makes the targets binary: positive → 1; negative,
uncertain and not mentioned → 0.

One consequence of the No Finding rule: in about 2% of studies, one section reads normal while the other hedges a
finding. Those studies keep No Finding = 1, and the hedged finding becomes 0. Almost all of them are in train:

| | train | val | test |
|---|---|---|---|
| MIMIC-CXR | 4,081 | 25 | 40 |
| ReXGradient | 1,308 | 85 | 95 |
| CheXpert+ | 342 | — | 1 |

This was kept deliberately. On MIMIC test, though, these studies are 15% of the No Finding images.

### pretrain: images

CheXpert+ `valid` is the test split; CheXpert+ has no val split. Each image takes its study's labels. Counts (the same
images as the earlier label set `mcr-v1`, image set sha256 `a3a862eb...`):

| dataset | train | val | test |
|---|---|---|---|
| CheXpert+ | 190,735 of 190,851 | — | 202 of 202 |
| MIMIC-CXR | 227,468 of 237,983 | 1,880 of 1,959 | 3,082 of 3,403 |
| ReXGradient | 72,853 of 72,854 | 5,185 of 5,185 | 5,220 of 5,220 |

Most of the MIMIC drop is reports with neither section.

### pretrain-nih: ChestX-ray14 and the label set intersection10

`mcrn-v1` adds NIH ChestX-ray14 (Wang et al., CVPR 2017) to pretraining. It has 112,120 images (PA or AP, 1024 ×
1024), and each image is its own study. All of them go in train, the official test list included, because RAD-DINO
pretrained on all of them too. (RAD-DINO took only MIMIC-CXR's official train split, as `pretrain` does.) So
ChestX-ray14 has no val or test images here, and SupProto MCRN's val and test cover the other three datasets only.
The three report-labelled datasets' images are `pretrain`'s, chosen by the same rules from the same exports.

ChestX-ray14 has no reports, so it has no LaB-RAG labels. Its own labels were text-mined from the reports (the
release table's `Finding Labels`). The label set `intersection10` keeps the CheXbert labels that ChestX-ray14's labels
cover, under CheXbert's names, so all four datasets share the same targets. A label is covered when the names match
or the CheXpert labeller's mention phrases include the NIH finding. This is the mapping the VinDr and PadChest
overlap sets use (reader `nih-chexbert-labels`, `CHEXBERT_FROM_NIH`):

| CheXbert label | ChestX-ray14 labels |
|---|---|
| Cardiomegaly, Edema, Consolidation, Pneumonia, Atelectasis, Pneumothorax | the same name |
| Pleural Effusion | Effusion |
| Lung Lesion | Mass, Nodule |
| Lung Opacity | Infiltration |
| Pleural Other | Pleural_Thickening, Fibrosis |

A ChestX-ray14 image is positive (1) for a label when any of its NIH labels is listed, and negative (0) otherwise.
The three report-labelled datasets keep their CheXbert values, and `chexbert-uncertain-negative` encodes all four.
No Finding is left out: CheXbert clears it on any finding except Support Devices, ChestX-ray14 on any of its 14.
CheXbert's Lung Opacity means that an opacity is mentioned, so it isn't a parent label: P(Lung Opacity |
Consolidation) is only .33-.41 in mcr-v2. ChestX-ray14's Emphysema and Hernia have no CheXbert label.

### pretrain-nih-brax: MCRNB, BRAX and every view

`mcrnb-v1` (the dataset MCRNB) adds BRAX to mcrn-v1's datasets, and keeps every view instead of only frontals, in
every split of every dataset: frontal, lateral and other (a view tag that is neither, or none). The report filter
stays: the three report-labelled datasets keep only studies with a labelled findings or impression section, as in
`pretrain`. RAD-DINO also pretrained on BRAX and on every view, but on MIMIC-CXR's whole official train split, so
MCRNB has ~31k fewer MIMIC images than RAD-DINO (studies without a labelled section).

BRAX has no official split, so all of it is train, as ChestX-ray14. Every image of its spreadsheet goes in (294 PNGs
on disk have no row and are left out). Its blank ViewPosition images (~27%, a frontal / lateral mix) are view other.
Its labels are the spreadsheet's, from the CheXpert labeller on the study report (1 / 0 / -1 / blank). They are the
same on each image of a study, which the reader (`brax-study-labels`) checks, because the pretraining label set is
keyed by study. BRAX keeps the intersection10 labels under the same names, encoded as the report label exports
(`chexbert-uncertain-negative`).

One more rule, in every dataset: the long edge is at most 5 times the short edge. BRAX has 9 images 1024 px wide
and 8,620 to 237,894 px tall (2 tagged PA, 1 L), which aren't radiographs and which the short-edge rule doesn't catch.
CheXpert+, MIMIC-CXR and ReXGradient reach 4.38, and ChestX-ray14 is all square, so only these 9 drop. Two of them
(the PA ones) are in brax-v1 / brax-v2, which stay as built.

BRAX leaves downstream for MCRNB models: the downstream sets are VinDr-CXR and PadChest.

### pretrain-nih-brax-frontal: MCRNB, frontal only

`mcrnb-frontal-v1` keeps only the images of `mcrnb-v1` tagged frontal (`view == frontal`), in every split. It is for
a frontal-only MCRNB round: in mcrnb-v1 the view mix differs a lot between sources (ChestX-ray14 has no laterals,
MIMIC-CXR's train is a third lateral). Everything else follows `pretrain-nih-brax`: the same datasets in the
same order, the report filter, the size and aspect rules and the label set. So its `data.csv` is mcrnb-v1's rows with
`view == frontal`, byte for byte.

Every image with view other is left out. In train, that is BRAX's 11,256 (11,251 untagged, 5 decubitus or oblique),
ReXGradient's 1,368 and MIMIC-CXR's 32. BRAX's untagged images aren't recovered. Its PhysioNet page says frontal and
lateral can share a series, and no upstream loader recovers them. Their DICOM headers give a view for about half of
them, by a rule that can't be checked against tagged images. That would add about 2,300 frontals (0.4%).

Counts in train: 622,482 images (mcrn-v1's 603,176 plus BRAX's 19,306), against mcrnb-v1's 828,501. BRAX keeps
19,306 of its 40,952 images (PA 13,958, AP 5,347, AP LLD 1). Its share of the training images drops from 4.9% to 3.1%,
and ChestX-ray14's rises from 13.5% to 18.0%.

### brax

BRAX has no official split. As in ProtoSSL's ECG datasets without one, patients are split 50 / 10 / 40 by its PTB-XL
stratifier. The classes are the labels (raw 1 = positive), 20-year age bins and sex, each the maximum over the
patient's kept images. Val and test keep all of a patient's kept images. Every label has a positive in every split.
The training subsets are ProtoSSL's: one positive per label is held out and added to every subset, and the rest are
subsampled by age bin × sex, nested from 8192 down to 256. The split and the subsets stratify on all 14 spreadsheet
labels. The labels are the release's CheXpert-labeller labels per image, and are encoded as upstream's
(uncertain → 0).

The label sets split the labels with ≥ 10 test positives (VinDr's floor) by whether they are intersection10 labels,
the labels SupProto MCRN is trained on (see [Downstream overlap](#downstream-overlap-against-intersection10)):

- `brax-overlap` (9): intersection10 without Edema (4 test positives).
- `brax-non-overlap` (3): Enlarged Cardiomediastinum (exactly 10 test positives, 12 in train), Fracture, Support
  Devices.

No Finding is in neither. brax-v1 has a single label set instead, `chexpert14` (all 14 labels), with the same images,
split and subsets.

Counts: 9,574 / 1,959 / 7,775 images (7,565 / 1,498 / 6,050 patients). `provenance.json`'s `counts` has the positives
and raw uncertain labels per label and split.

### Downstream overlap against intersection10

The downstream label sets of brax-v2, vindr-v3 and padchest-v3 are for the MCRN models. A label is overlap when it
maps to an intersection10 label, the labels SupProto MCRN is trained on, by the CheXpert labeller's mention phrases
(the same mapping as intersection10's own NIH labels; one semantic match, PadChest's calcified granuloma). The rules
record the mapping (`overlap_mapping`), and the build checks that each target is an intersection10 label. No Finding /
normal isn't a finding and is in neither set. Each dataset keeps its own label names, and labels are not merged
within a dataset. The split and the subsets still stratify on the older manifests' classes, so these manifests'
`data.csv` is byte-identical to brax-v1's, vindr-v2's and padchest-v2's.

vindr-v4 and padchest-v4 are the v3s plus one label set each, `vindr` (18) and `padchest` (31): the union of the
dataset's overlap and non-overlap labels, in that order. It is a label set of its own because transfer assigns
prototypes per label set, so a union result can't be averaged from the two.

vindr-v5 and padchest-v5 keep this definition of overlap, over the labels that can be scored (next section).

### Downstream images and labels: one image per patient, scorable labels

vindr-v5, padchest-v5, chexchonet-v2, midrc-sccm-virus-v2 and covid-19-ny-sbu-v1 share two rules
(`protossl_rad.datasets.cxr._downstream_rules`). The older downstream manifests, brax and google-four-findings keep all
of a patient's images and choose labels by counts.

**Images.** Val and test keep the first image of each patient, as ProtoSSL's ECG datasets do, so a patient with a long
stay doesn't outweigh the others. Train keeps the first image of each study. The rule is applied after the patient
split, so the splits are those of the older manifests. "First" is by:

- padchest: the study date
- chexchonet: `cxr_time_offset` (each image is its own study, so train keeps all)
- midrc-sccm-virus and covid-19-ny-sbu: the study date, then the acquisition date and time, then the content date and
  time. Where a file has no acquisition date, its acquisition time is a 000000 placeholder, and the study's time is used.
- vindr: nothing to choose, each image is its own patient (the release has no patient ids)

Ties go to the lower image id. The content time matters for the two DICOM sets: some scanners (Carestream, GE) store
an exposure twice, as the standard image and as a line-enhanced copy, and no header tag marks the copy. The copy is
created later, so the rule leaves nearly all of them out without a cutoff on the pixels.

**Labels.** A label set is every label of the source whose test AUROC has a 95% CI within ±0.10, whatever its true
value (Hanley and McNeil, on the kept test images). The fewest positives that takes depend on the negatives: 35 of
VinDr's 3,000 test images, 36 of MIDRC's 922, 38 of COVID-19-NY-SBU's 426. Only labels that aren't findings or are
catch-alls are left out by name. The sets are written out in the code, and the build fails if the rule gives other
labels.

### google-four-findings

Google's ChestX-ray14 expert labels (Majkowska et al., Radiology 2019) cover four findings: fracture, pneumothorax,
airspace opacity and nodule or mass. Three radiologists read each image, adjudicated until they agreed. The labels
are a separate release, linked into ChestX-ray14's root at `derived/nih-google-labels` (its
`four_findings_expert_labels/` is read), with a validation set (2,414
images) and a test set (1,962 images, from ChestX-ray14's official test list), no patient in both. Google released
no training labels.

The test split is Google's test set as released, so results compare with published ones. Google's validation
patients are split 85 / 15 into train and val by ProtoSSL's PTB-XL stratifier (labels, 20-year age bins, sex). The
patient id, age, sex and view come from ChestX-ray14's `Data_Entry_2017_v2020.csv`; Google's copies of them are
checked against it. Each image is its own visit, so the study is the image. ChestX-ray14's own text-mined labels
aren't used. The training subsets are BRAX's method (one positive per label held out, the rest by age bin × sex),
nested from 2048 down to 256. At each step a stratum with fewer than 2 rows left joins the largest one, which sklearn's
stratified split needs, e.g. the 1 training image of age 0 and sex M (the same rule in PadChest, e.g. its 2 images
of sex O; BRAX never has a stratum that small).

Counts: 2,173 / 241 / 1,962 images (710 / 125 / 860 patients). The view mix differs between Google's sets: its
validation set is 88% AP, its test set 57%. Test positives: fracture 72, pneumothorax 195, airspace opacity 1,135,
nodule or mass 295. Val has few (fracture 7, pneumothorax 5).

### vindr

VinDr-CXR (Nguyen et al., Sci Data 2022) has 18,000 adult PA chest X-rays as DICOM, with image labels by
radiologists who read the images: each training image by 3 of 17 radiologists independently, each test image by the
consensus of 5. A training image is positive for a label when at least 2 of its 3 readers marked it (the reader
`vindr-majority`). The test labels are used as released.

The DICOMs keep no patient id, study or view tag, so each image is its own patient and study, and every image is
frontal by the release's data filtering ("only valid PA-view CXRs of adults were retained"). Age and sex are missing
for many images, so the split stratifies on the labels only. The test split is the official test set. The official
training images are split 90 / 10 into train and val by ProtoSSL's stratifier, on the majority positives of the
split classes (`STRATIFY_LABELS`, the 19 labels of vindr-v2's two label sets, No finding included). The training
subsets hold out one positive per split class, as BRAX's, and draw the rest without strata (no age or sex), nested
from 8192 down to 256.

The label sets keep VinDr's own label names and split them by whether they map to an intersection10 label (see
[Downstream overlap](#downstream-overlap-against-intersection10)):

- `vindr-overlap` (13): the labels the CheXpert labeller's mention phrases map to an intersection10 label. The rules
  record which one: Cardiomegaly, Pneumonia, ILD (Lung Opacity), Pulmonary fibrosis (Pleural Other), Nodule/Mass and
  Lung tumor (Lung Lesion), Pleural thickening (Pleural Other), Pleural effusion, Consolidation, Atelectasis, Lung
  Opacity, Infiltration (Lung Opacity), Pneumothorax.
- `vindr-non-overlap` (5): Aortic enlargement, Calcification, Tuberculosis, Mediastinal shift, Rib fracture (Fracture
  isn't an intersection10 label). Aortic enlargement is borderline: "contour" is one of Enlarged Cardiomediastinum's
  phrases, which isn't an intersection10 label either.

vindr-v5 drops Pneumothorax (18 test positives), Mediastinal shift (20) and Rib fracture (11), whose test AUROC can't
be estimated within ±0.10: `vindr-overlap` has 12 labels, `vindr-non-overlap` 3, `vindr` 15. Its `data.csv` is
vindr-v4's.

Up to vindr-v4, No finding, labels with fewer than 10 test positives (Edema, Clavicle fracture, COPD, Lung cyst,
Emphysema, Enlarged PA, Lung cavity) and the catch-alls Other lesion and Other disease(s) are in neither set. vindr-v1
and vindr-v2 define overlap against chexbert14 instead: `vindr-overlap` (15) has No finding and Rib fracture too, and
`vindr-non-overlap` (4) doesn't have Rib fracture.

The images are decoded by `read_dicom_image` into the image cache: the modality rescale, then the file's linear VOI
window if it has one (97% do), else min-max over the image, with MONOCHROME1 inverted. About a third of the files are
JPEG 2000, which needs the `dicom` extra.

Counts: 13,496 / 1,504 / 3,000 images. Train has 37 Rib fracture and 52 Pneumothorax positives. Val is thin for some
labels: Rib fracture 4, Atelectasis 6, Pneumothorax 6, Mediastinal shift 8.

### padchest

PadChest (Bustos et al., Med Image Anal 2020) labels each image with terms from its report's sentences: either
physicians or PadChest's RNN (trained on the physicians' labels) assigned them. Only the 26,432 physician-labelled
frontal images (Projection PA, AP or AP_horizontal) are used, which avoids labeller-model noise. They are still labels
read from reports, not from images. Terms are stripped of surrounding whitespace (the table has e.g.
`' pleural effusion'`). An image is positive for a term when the term is in its list (the reader `padchest-labels`).

As for BRAX, patients are split 50 / 10 / 40 by ProtoSSL's stratifier. The classes are `STRATIFY_LABELS` (the 32
terms of padchest-v2's two label sets, normal included), 20-year age bins (study year − birth year) and sex. Val and
test keep all of a patient's kept images. The training subsets are BRAX's method over `STRATIFY_LABELS`, nested from
8192 down to 256. The
16-bit PNGs span the full 16-bit range (display-windowed), so they are scaled linearly to 8 bits like ReXGradient's.

Up to padchest-v4, both label sets were a selection by hand of 31 of PadChest's terms, the rarest with 185 of these
images (other terms as frequent were left out):

- `padchest-overlap` (12): terms that map to an intersection10 label (see
  [Downstream overlap](#downstream-overlap-against-intersection10)). 11 match the CheXpert labeller's mention phrases:
  cardiomegaly, interstitial pattern (Lung Opacity), pleural effusion, pneumonia, apical pleural thickening (Pleural
  Other), infiltrates (Lung Opacity), laminar atelectasis, increased density (Lung Opacity), atelectasis, nodule (Lung
  Lesion), consolidation. Calcified granuloma (Lung Lesion) is a semantic match: Lung Lesion already has nodule, and
  nothing like it is non-overlap.
- `padchest-non-overlap` (19): terms that map to no intersection10 label: COPD signs, aortic elongation, scoliosis,
  vertebral degenerative changes, air trapping, aortic atheromatosis, kyphosis, hemidiaphragm elevation, hiatal hernia,
  bronchiectasis, emphysema, goiter; the fractures callus rib fracture and vertebral anterior compression (Fracture);
  vascular hilar enlargement (no other Edema term; its relatives aortic elongation and atheromatosis are non-overlap,
  like VinDr's Aortic enlargement); the devices pacemaker, NSG tube, endotracheal tube, central venous catheter via
  jugular vein (Support Devices).

normal is in neither. padchest-v1 and padchest-v2 define overlap against chexbert14 instead: `padchest-overlap` (20)
is normal, the 11, calcified granuloma, callus rib fracture, vertebral anterior compression, vascular hilar
enlargement and the 4 devices; `padchest-non-overlap` (12) is the first 12 non-overlap terms above.

The CheXpert labeller's `no_finding` phrases (copd, emphysema, kyphosis, granuloma, hernia, ...) only clear No
Finding and set no label, so they don't count as overlap. Two literal phrase matches are in neither set:
pseudonodule ("nodule") and tuberculosis sequelae ("tube").

padchest-v5 has every term that can be scored but normal, unchanged and suboptimal study, 69 in all: the 31 and 38
more. `padchest-overlap` (18) adds alveolar pattern (Lung Opacity, the phrase "airspace disease"), hilar congestion
and heart insufficiency (Edema, "vascular congestion" and "heart failure"), pulmonary mass and granuloma (Lung
Lesion), and pleural thickening (Pleural Other). `padchest-non-overlap` (51) has the others, pseudonodule and
tuberculosis sequelae included. Some terms are close to each other (aortic elongation and its supra-aortic and
descending forms, the pacing devices). Its training subsets hold out a positive of each of the 69.

Counts of padchest-v4: 13,217 / 2,634 / 10,581 images (12,116 / 2,426 / 9,697 patients). padchest-v5: 13,033 / 2,426 /
9,697 images of the same patients. Its rarest labels have 36 or 37 test positives, and val is thin for them (6 for
superior mediastinal enlargement).

### chexchonet

CheXchoNet (Elias and Bhave, PhysioNet 2024) pairs PA chest X-rays with labels from echocardiograms done within 12
months of them: SLVH (severe left ventricular hypertrophy) and DLV (dilated left ventricle). With midrc-sccm-virus it
is the semantically non-overlapping downstream data: no radiograph finding or report is behind its labels, for any
pretraining label set.

The label set is the release's two binary labels. Its third, `composite_slvh_dlv`, is their union and left out. The
continuous measures behind them (`ivsd`, `lvpwd`, `lvidd`) and the device and transplant flags aren't labels. Analyses
can read them from `metadata.csv`.

The release has the images only as 224 × 224 px jpegs, with CLAHE applied, so no minimum size applies and models that
run at a higher resolution see upsampled images. Every image is PA by the release's filtering. There is no study id, so
each image is its own study. 15 images show no film, only noise or black, and are left out (`BLANK_IMAGES`, by file
sha256, since the file names hold the release's patient ids). They were found by eye among the images with the least
large-scale structure. A few inverted films and laterals are left in.

Patients are split 50 / 10 / 40 as PadChest's, on the two labels, age bins and sex, with training subsets nested from
32768 down to 256.

Counts of chexchonet-v1: 35,654 / 7,336 / 28,584 images (12,355 / 2,458 / 9,876 patients). chexchonet-v2 has the same
training images and one image per patient in val and test: 35,654 / 2,458 / 9,876. Its positive images: SLVH 3,077 /
189 / 791, DLV 2,324 / 97 / 379.

### midrc-sccm-virus

MIDRC's Open-A1_SCCM_VIRUS (data.midrc.org) has the imaging of hospital patients in the SCCM VIRUS registry, which
took patients tested for COVID-19. The labels are the comorbidities of the registry's case form, abstracted from the
chart, not read from the images or their reports. They hold for the case, so every image of a case has the same labels
(`key` is `patient_id`).

The dataset root holds the portal's zips unpacked, without the CTs: `images/<case>/<study>/<series>/<image>.dcm`, and
`clinical/MIDRC_Cases_table.json`, the portal's case table (Exploration > Cases, exported as JSON).

**Blank = no is an assumption.** The portal stores only the conditions a case has. A condition that isn't listed is
taken as absent, also for the 315 kept cases with none. The share of cases without any falls with age, as it should,
but that doesn't prove that the form was filled in for every case. State this with any result on these labels.

The label set is every condition that can be scored (see
[above](#downstream-images-and-labels-one-image-per-patient-scorable-labels)), 14 of them, in MIDRC's own names.
midrc-sccm-virus-v1 had the same 14, as the conditions of at least 90 cases. COVID-19 is left out: it is the registry's
entry criterion, not a comorbidity.

Left out, of 5,633 CR and DX images: not frontal 228, under 18 years 42, not a chest image 40, screenshots (color or
8-bit) 30, dual-energy bone and soft-tissue images 16, corrupt pixels 1. Half of the images have no ViewPosition.
Those are frontal unless the series or study description names another view or several, which was checked by eye on all
of them. Six images tagged PA are laterals (`LATERAL_IMAGES`). Ages are the case table's, else the DICOMs'. 98 kept
cases have neither and count as 90: the table's ages stop at 89, so theirs are likely hidden for being higher.

The images are decoded by `read_midrc_image`: as VinDr's, and a file with a VOI lookup table and no window goes
through the table. 38 films show inverted gray levels when displayed as their headers say, which no header field tells
apart, so the reader inverts them back from a list (`INVERTED_IMAGES`, found by eye). All but one file are JPEG
Lossless, which needs `pylibjpeg-libjpeg` (in the `dicom` extra). Some films have a line-enhanced copy (Carestream
DRX-Revolution, GE Optima). v1 keeps the copies; in v2 none that we know of is left in val or test, and 2 in train.

Cases are split 50 / 10 / 40 as PadChest's patients, on the 14 conditions, age bins and sex, with training subsets
nested from 2048 down to 256.

Counts of midrc-sccm-virus-v1: 2,544 / 613 / 2,119 images (1,152 / 230 / 922 cases). midrc-sccm-virus-v2: 2,252 / 230 /
922 images of the same cases. Cases with each condition:

| condition | train | val | test |
|---|---|---|---|
| Hypertension | 682 | 136 | 546 |
| Dyslipidemia/Hyperlipidemia | 464 | 93 | 372 |
| Diabetes (DM) | 429 | 86 | 344 |
| Obesity | 304 | 61 | 243 |
| Chronic Kidney Disease | 273 | 54 | 218 |
| Coronary Artery Disease | 193 | 39 | 155 |
| Chronic Pulmonary Disease(Not Asthma) | 174 | 35 | 139 |
| Congestive Heart Failure | 140 | 28 | 112 |
| Asthma (Physician Diagnosed) | 138 | 27 | 110 |
| Valvular Heart Disease | 117 | 23 | 93 |
| OSA/ Home CPAP/Bi-Pap Use | 90 | 18 | 72 |
| Depression | 82 | 16 | 66 |
| History Of Solid Organ Or BoneMarrow Transplant | 53 | 11 | 43 |
| Cardiac Arrhythmias | 51 | 10 | 41 |

Val is thin for the last ones.

### covid-19-ny-sbu

COVID-19-NY-SBU (TCIA, Stony Brook University, CC BY 4.0) has the imaging of COVID-19 patients, with comorbidities that
were abstracted from the chart by hand. They hold for the patient (`key` is `patient_id`). Unlike MIDRC's, they have an
explicit no, and NA where the answer isn't known.

The dataset root holds the CR and DX images of the Imaging Data Commons (v26),
`images/<patient>/<study>/<series>/*.dcm`, and its clinical table, `clinical/covid_19_ny_sbu_clinical.parquet` (read
with pyarrow, in the `parquet` extra).

Only patients with an answer to all eight comorbidities are kept, 1,064 of 1,365, so that every label is scored on the
same patients and the patients don't depend on which labels are. Left out, of 13,645 images: a comorbidity not known
2,377, not frontal 9, not a chest image 5.

The label set is the comorbidities that can be scored: Hypertension, Diabetes, Coronary artery disease and Other lung
disease (asthma, ILD, pulmonary hypertension, ...). Malignancy just misses (36 test positives, 38 are needed), and
heart failure, chronic kidney disease and COPD are rarer. Obesity isn't one of the abstracted comorbidities, only a
flag of the measured BMI.

Half of the images are line-enhanced copies of a standard film. Judged by their pixels, none is left in val or test
and 3 are in train.

Patients are split 50 / 10 / 40 as PadChest's, on all eight comorbidities, age bins and sex, with training subsets
nested from 2048 down to 256.

Counts: 2,535 / 105 / 426 images (533 / 105 / 426 patients). Patients with each label in val and test: Hypertension 46
/ 185, Diabetes 26 / 103, Coronary artery disease 15 / 60, Other lung disease 15 / 62. Val is thin.

## Building and verifying

`build_data_manifest build`:

1. copies the recipe's non-release inputs into `sources/`, each checked against its own manifest
2. derives `data.csv` from the source datasets
3. reads every label set as runs do, and fails if any image has no label row
4. writes `provenance.json`: the sha256 of every release file read, the rules, the label sets, the counts and the
   checksums of every file
5. makes the files read-only and publishes the directory with a single rename

It refuses to overwrite an existing manifest, and refuses to run from a checkout that isn't clean. Run it as a job, so
the recorded commit is the code that ran: `experiments/data-manifests.sh` builds mcr-v2, mcrn-v1, mcrnb-v1,
mcrnb-frontal-v1, brax-v1, google-four-findings-v2, vindr-v2, padchest-v2, brax-v2, vindr-v3, padchest-v3, vindr-v4,
padchest-v4, chexchonet-v1, midrc-sccm-virus-v1, vindr-v5, padchest-v5, chexchonet-v2, midrc-sccm-virus-v2 and
covid-19-ny-sbu-v1, each followed by a verify job, and skips those already built. The v2s add training subsets to the
v1s (built at 99051ad, same images, splits and labels), which stay as they are but re-derive only at that commit.
brax-v2, vindr-v3 and padchest-v3 redefine the label sets of brax-v1, vindr-v2 and padchest-v2 (same `data.csv`),
which re-derive only at their build commits. vindr-v4 and padchest-v4 add the union label set to the v3s (same
`data.csv`), and brax-v2 and the v3s re-derive only at theirs. The v5s and v2s change which images are kept or the
labels of vindr-v4, padchest-v4, chexchonet-v1 and midrc-sccm-virus-v1, which re-derive only at their build commits.

The pretrain recipes read the cached parsed metadata of CheXpert+ and ReXGradient (their image sizes come from PNG
headers), cached on every node; a node without it builds it, which reads every PNG header. It prints `provenance.json`'s
sha256, the manifest's identity, which runs record.

`build_data_manifest verify <manifest> --dataset ...` checks a manifest from any later commit. It:

- checks every file against `provenance.json`, and the release files against their recorded sha256
- re-derives `data.csv`, the label sets, the rules and the counts with the current code, and compares them

## Using a manifest

```python
from protossl_rad.datasets.cxr import make_manifest_dataset, open_data_manifest

manifest = open_data_manifest(path)  # manifest.sha256: its provenance.json's, what runs record
common = dict(dataset_paths=dataset_paths, split="train")
images_only = make_manifest_dataset(manifest, **common)  # ProtoSSL MCR: no label file is read
labelled = make_manifest_dataset(manifest, **common, label_set="chexbert14")  # SupProto MCR
```

The trainer takes `--data-manifest DIR --labels NAME --dataset NAME ROOT ...`. Its exports record the manifest, its
sha256, the image set sha256, and the label set's name, identity (`label_set_id`, the sha256 of its entry) and
encoding. A stage that starts from a labelled bank checks that the bank was labelled on the same
image set, label set, label subset and training subset. Exports from before data manifests record only
`label_set_images_sha256`, which is checked as the image set.

Patient and image ids (`source_ids`, `sample_ids`) are numbered over the dataset's rows in the manifest, all splits
included. So they don't depend on the split or the subset.

The image cache is node-local, under the dataset's name. `cache_cxr_images --data-manifest DIR --dataset NAME ROOT`
caches a manifest's images of a dataset, and `check_cxr_cache --data-manifest DIR --dataset NAME ROOT ...` checks them.
This mode covers datasets without a source dataset class, such as ChestX-ray14. Pretraining doesn't build the cache,
so `experiments/image-cache.sh` builds `mcrn-v1`'s on every node. `experiments/image-cache-mcrnb.sh` builds
`mcrnb-v1`'s on one node and copies it to the others (`slurm/copy-image-cache.sh`: rsync of the missing files, no
completeness markers), then checks every node.

## Caveats

- These are report labels, so they carry the usual CheXbert / CheXpert labeller errors. They also reflect reporting
  conventions and clinical context, not only the image. Prefer image-grounded labels (e.g. VinDr-CXR, the CheXpert
  radiologist val/test sets) for evaluation.
- RAD-DINO was pretrained on BRAX and ChestX-ray14, so a RAD-DINO baseline on either is contaminated.
- PadChest's view metadata is occasionally wrong, accepted as noise. A view classifier trained on PadChest's
  DICOM-tagged images (ImageNet DINOv2 features, logistic regression) flagged 267 kept images; by eye about 105 of
  them are laterals marked frontal (0.4%; most have no DICOM ViewPosition, about 18 have a PA / AP one) and 15-25 are
  no usable chest film (blank, cropped, shoulder films, rotated). 671 kept images are of children under 10 (PadChest
  flags 58 as pediatric). None are excluded.
- VinDr-CXR's training labels are noisy: the 3 readers often disagree (Atelectasis: 187 images marked by any reader,
  62 by a majority).
