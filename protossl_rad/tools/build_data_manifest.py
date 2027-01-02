"""Build or verify a data manifest (see protossl_rad.datasets.cxr._data_manifest and docs/data-manifests.md).

build: copy the recipe's inputs that aren't part of a dataset release into sources/ (release files are never copied),
derive data.csv from the source datasets, record the label sets and the sha256 of every release file read, check that
every image has a row in every label set, and write provenance.json. The manifest appears at --out by one rename once
complete; an existing one is never overwritten. Needs a clean git checkout (a job via slurm/submit.sh) so the recorded
commit is the code that ran.

verify: check every file against provenance.json and the release files against their recorded sha256, then re-derive
data.csv, the label sets and the counts with the current code and compare. Exits non-zero on any mismatch.

recipes:
  pretrain              pretraining datasets (role pretrain): the frontal images >= 518 px of the official splits, of
                        studies with a LaB-RAG report label (findings or impression); label set chexbert14 = the copied
                        LaB-RAG exports
  pretrain-nih          the pretrain recipe's datasets plus every frontal image >= 518 px of NIH ChestX-ray14, all
                        in train (its official test list included, as RAD-DINO); label set intersection10 = the
                        CheXbert labels ChestX-ray14's own labels cover: the copied LaB-RAG exports, ChestX-ray14's
                        Finding Labels mapped onto them
  pretrain-nih-brax     the pretrain-nih recipe's datasets plus every image >= 518 px of BRAX's spreadsheet, all in
                        train, and every view (frontal, lateral, other) in every split, long / short edge <= 5,
                        the report filter kept; label set intersection10, BRAX's labels its spreadsheet's CheXpert
                        labeller labels per study
  pretrain-nih-brax-frontal
                        the pretrain-nih-brax recipe with only the images tagged frontal, in every split (lateral and
                        other left out: BRAX's untagged images, ReXGradient's and MIMIC-CXR's other)
  brax                  BRAX (role downstream): the frontal images >= 518 px, ProtoSSL's stratified patient split and
                        nested training subsets over exactly these; label sets brax-overlap, brax-non-overlap and brax
                        (both) = the release spreadsheet's labels
  google-four-findings  ChestX-ray14 (role downstream): the images of Google's expert labels (linked into the dataset
                        root at derived/nih-google-labels), test = Google's test set, Google's validation patients
                        split into train and val, nested training subsets; label set google-four-findings = Google's
                        adjudicated labels

the recipes below keep the first image of each patient in val and test and of each study in train, and their label sets
are every label whose test AUROC has a 95% CI within +-.10 (protossl_rad.datasets.cxr._downstream_rules):
  vindr                 VinDr-CXR (role downstream): its labelled images, test = the official test set, the official
                        training images split into train and val, nested training subsets; label sets
                        vindr-overlap, vindr-non-overlap and vindr (both) = the radiologists' image labels (training
                        images: majority of 3 readers)
  padchest              PadChest (role downstream): the physician-labelled frontal images >= 518 px, ProtoSSL's
                        stratified patient split and nested training subsets; label sets padchest-overlap,
                        padchest-non-overlap and padchest (both) = the release table's labels
  chexchonet            CheXchoNet (role downstream): every image but the blank ones, 224 x 224 px as released,
                        ProtoSSL's stratified patient split and nested training subsets; label set chexchonet = the
                        release's echo labels SLVH and DLV
  midrc-sccm-virus      MIDRC Open-A1_SCCM_VIRUS (role downstream): the adults' frontal chest images >= 518 px, ProtoSSL's
                        stratified split by case and nested training subsets; label set midrc-sccm-virus = the
                        comorbidities of the portal's case table
  covid-19-ny-sbu       COVID-19-NY-SBU (role downstream): the adults' frontal chest images >= 518 px of the patients
                        whose comorbidities are all known, ProtoSSL's stratified patient split and nested training
                        subsets; label set covid-19-ny-sbu = the comorbidities of the clinical table

    python -m protossl_rad.tools.build_data_manifest build --recipe pretrain --out DIR \\
        --dataset mimic-cxr /path/to/mimic-cxr --report-labels mimic-cxr /path/to/labels/mimic ...
    python -m protossl_rad.tools.build_data_manifest build --recipe brax --out DIR --dataset brax /path/to/brax
    python -m protossl_rad.tools.build_data_manifest build --recipe google-four-findings --out DIR \\
        --dataset chestx-ray14 /path/to/chestx-ray14
    python -m protossl_rad.tools.build_data_manifest verify DIR --dataset NAME PATH ...
"""

import argparse
import datetime
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

import protossl_rad
from protossl_rad.datasets import file_sha256
from protossl_rad.datasets.cxr import DATASETS, PRETRAIN_MIN_SHORT_EDGE, PRETRAIN_VIEWS, make_dataset
from protossl_rad.datasets.cxr import (
    _brax_dataset,
    _chestxray14_dataset,
    _chexchonet_dataset,
    _data_manifest,
    _downstream_rules,
    _midrc_dataset,
    _midrc_image_lists,
    _nysbu_dataset,
    _padchest_dataset,
    _splits,
    _vindr_dataset,
)
from protossl_rad.datasets.cxr._data_manifest import (
    DATA_COLUMNS,
    DATA_FILE,
    DATA_MANIFEST_FORMAT,
    PROVENANCE_FILE,
    SOURCES_DIR,
    SPLITS,
    VIEWS,
    data_table_bytes,
    image_set_sha256,
    read_data_table,
    read_provenance,
)
from protossl_rad.datasets.cxr._manifest_labels import read_label_set, read_raw_labels, validate_label_set
from protossl_rad.datasets.cxr._report_labels import (
    CHEXBERT_LABELS,
    NO_FINDING_CLEARED_BY,
    REPORT_LABELER,
    REPORT_SECTIONS,
    build_report_labels,
    read_section_manifest,
    section_dir,
)
from protossl_rad.defines import METADATA_VERSION, UNKNOWN_LABEL

# a dataset release's own checksum list (PhysioNet), recorded when present: pins the image files without hashing them
RELEASE_CHECKSUMS = "SHA256SUMS.txt"
# where the report label export is produced; its manifests record the commit but not the repo
REPORT_LABELS_UPSTREAM = {
    "repo": "https://github.com/uc-cdis/label-boosted-RAG-for-RRG",
    "code": ["src/labrag/labelers/chexbert.py", "src/labrag/stages/labels.py"],
}
SECTION_FILES = ("labels.csv", "manifest.json")
UNCERTAIN_NEGATIVE = "chexbert-uncertain-negative"
BINARY = "binary"


def code_version() -> dict:
    repo = Path(protossl_rad.__file__).resolve().parent.parent

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout

    try:
        return {"commit": git("rev-parse", "HEAD").strip(), "dirty": bool(git("status", "--porcelain").strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def release_files(recipe, name: str, path: str) -> dict[str, str]:
    # the dataset's metadata tables the recipe parses, and its release checksum list if it has one
    files = list(recipe.metadata_files(name))
    if (Path(path) / RELEASE_CHECKSUMS).exists():
        files.append(RELEASE_CHECKSUMS)
    return {f: file_sha256(Path(path) / f) for f in files}


def manifest_files(root: Path, rel: str) -> dict[str, str]:
    # every file under root/rel, by its path relative to root
    return {str(p.relative_to(root)): file_sha256(p) for p in sorted((root / rel).rglob("*")) if p.is_file()}


@dataclass
class Derived:
    table: pd.DataFrame  # DATA_COLUMNS, one row per image
    label_sets: dict[str, dict]
    rules: dict  # how the images were selected, recorded verbatim so a reader needn't find the code


# the pretraining datasets without reports (recipes pretrain-nih and pretrain-nih-brax)
NIH = "chestx-ray14"
BRAX = "brax"
NO_REPORTS = (NIH, BRAX)
# how the pretrain recipes combine a study's report labels
REPORT_LABEL_RULES = {
    "labeler": REPORT_LABELER,
    "sections": list(REPORT_SECTIONS),
    "combine": "per label, the first of positive (1), uncertain (-1), negative (0) found, else blank",
    "no_finding": f"cleared where any of {NO_FINDING_CLEARED_BY} is positive",
}


def report_paths(dataset_paths: dict[str, str]) -> dict[str, str]:
    # the datasets of a pretraining recipe that have a LaB-RAG report label export
    return {name: path for name, path in dataset_paths.items() if name not in NO_REPORTS}


class PretrainRecipe:
    role = "pretrain"
    name = "pretrain"

    @property
    def views(self) -> tuple[str, ...]:
        # the views kept, in every split (looked up on each call, tests patch PRETRAIN_VIEWS)
        return PRETRAIN_VIEWS

    def metadata_files(self, name: str) -> tuple[str, ...]:
        return DATASETS[name].metadata_files

    def check(self, dataset_paths: dict[str, str]):
        allowed = [name for name in _data_manifest.role_datasets(self.role) if name not in NO_REPORTS]
        if not set(dataset_paths) <= set(allowed):
            raise SystemExit(f"recipe {self.name} takes pretraining datasets ({allowed}), got {sorted(dataset_paths)}")

    def copy_inputs(self, args: argparse.Namespace, dataset_paths: dict[str, str], root: Path) -> dict:
        # the LaB-RAG report label export of every dataset with reports -> sources/<export name>/, each file checked
        # against its manifest
        report_labels = dict(args.report_labels or [])
        if set(report_labels) != set(report_paths(dataset_paths)):
            raise SystemExit(f"--report-labels must name every --dataset with reports, got {sorted(report_labels)}")
        inputs = {}
        for name in report_paths(dataset_paths):
            export = DATASETS[name].report_labels_dataset
            sections = {}
            for section in REPORT_SECTIONS:
                src = section_dir(report_labels[name], section)
                dst = section_dir(str(root / SOURCES_DIR / export), section)
                dst.mkdir(parents=True)
                for f in SECTION_FILES:
                    shutil.copyfile(src / f, dst / f)
                # checks the copied manifest's config and the copied labels against it
                manifest = read_section_manifest(dst, export, section)
                if file_sha256(dst / "labels.csv") != manifest["outputs"]["labels.csv"]:
                    raise SystemExit(f"{src}/labels.csv doesn't match its manifest")
                sections[section] = {
                    "source": str(src),
                    "n_studies": manifest.get("n_studies"),
                    "upstream_commit": manifest.get("commit"),
                    "finished": manifest.get("finished"),
                }
            inputs[name] = {"report_labels": {"copied_to": f"{SOURCES_DIR}/{export}", "sections": sections}}
        return {"datasets": inputs, "report_labels_upstream": REPORT_LABELS_UPSTREAM}

    def report_labelled(self, dataset_paths: dict[str, str], root: Path) -> tuple[list[pd.DataFrame], dict]:
        # the images of the report-labelled studies of every dataset with reports, and each one's label set source
        frames, label_sources = [], {}
        for name, path in report_paths(dataset_paths).items():
            export = DATASETS[name].report_labels_dataset
            rel = f"{SOURCES_DIR}/{export}"
            labelled = build_report_labels(str(root / rel), dataset=export).index
            known = set()
            for split in SPLITS:
                # metadata only, no images are read
                known |= set(make_dataset(name, dataset_path=path, split=split, use_cache=False)._df["study_id"])
                kept = make_dataset(
                    name,
                    dataset_path=path,
                    split=split,
                    views=self.views,
                    min_short_edge=PRETRAIN_MIN_SHORT_EDGE,
                    use_cache=False,
                )._df
                frames.append(kept[kept["study_id"].isin(labelled)].assign(dataset=name, train_subset=pd.NA))
            # every labelled study has images, a miss means the label export and the metadata disagree on study ids
            unknown = labelled.difference(sorted(known))
            if not unknown.empty:
                raise ValueError(f"{len(unknown)} labelled studies not in {name} metadata: {list(unknown[:5])}")
            label_sources[name] = {
                "root": "manifest",
                "path": rel,
                "reader": "labrag-report-labels",
                "reader_args": {"dataset": export},
                "files": manifest_files(root, rel),
            }
        return frames, label_sources

    def derive(self, dataset_paths: dict[str, str], root: Path) -> Derived:
        frames, label_sources = self.report_labelled(dataset_paths, root)
        label_sets = {
            REPORT_LABELER: {
                "label_names": list(CHEXBERT_LABELS),
                "key": "study_id",
                "coding": "chexbert",
                "encoding": UNCERTAIN_NEGATIVE,
                "datasets": label_sources,
            }
        }
        rules = {
            "splits": "the official release splits (CheXpert+ valid is test; CheXpert+ has no val)",
            "views": list(self.views),
            "min_short_edge": PRETRAIN_MIN_SHORT_EDGE,
            "metadata_version": METADATA_VERSION,
            "studies": "studies with a labelled findings or impression section (not the export's findings+impression)",
            "report_labels": REPORT_LABEL_RULES,
        }
        return Derived(table=pd.concat(frames)[DATA_COLUMNS], label_sets=label_sets, rules=rules)


class PretrainNihRecipe(PretrainRecipe):
    # the pretrain recipe's datasets plus every image of ChestX-ray14, which has no reports: one label set, the
    # CheXbert labels ChestX-ray14's own labels cover
    name = "pretrain-nih"
    label_set = "intersection10"
    no_reports: tuple[str, ...] = (NIH,)  # the datasets without reports it takes, all required

    def metadata_files(self, name: str) -> tuple[str, ...]:
        if name == NIH:
            return (_chestxray14_dataset.METADATA_FILE,)
        if name == BRAX:
            return (_brax_dataset.METADATA_FILE,)
        return super().metadata_files(name)

    def check(self, dataset_paths: dict[str, str]):
        given = set(dataset_paths) - set(report_paths(dataset_paths))
        if given != set(self.no_reports):
            raise SystemExit(
                f"recipe {self.name} takes --dataset {' and '.join(self.no_reports)} besides the datasets with "
                f"reports, got {sorted(dataset_paths)}"
            )
        super().check(report_paths(dataset_paths))

    def derive(self, dataset_paths: dict[str, str], root: Path) -> Derived:
        m = _chestxray14_dataset
        frames, label_sources = self.report_labelled(dataset_paths, root)
        path = dataset_paths[NIH]
        nih = m.derive_nih_pretrain_images(path, views=self.views, min_short_edge=PRETRAIN_MIN_SHORT_EDGE)
        frames.append(nih.assign(dataset=NIH))
        label_sources[NIH] = {
            "root": "dataset",
            "path": m.METADATA_FILE,
            "reader": "nih-chexbert-labels",
            "reader_args": {},
            "files": {m.METADATA_FILE: file_sha256(Path(path) / m.METADATA_FILE)},
        }
        label_sets = {
            self.label_set: {
                "label_names": list(m.CHEXBERT_FROM_NIH),
                # ChestX-ray14's study is its image
                "key": "study_id",
                "coding": "chexbert",
                "encoding": UNCERTAIN_NEGATIVE,
                "datasets": label_sources,
            }
        }
        rules = {
            "splits": "the official release splits (CheXpert+ valid is test; CheXpert+ has no val); all of "
            "ChestX-ray14 is train, its official test list included, as RAD-DINO pretrained on it",
            "views": list(self.views),
            "min_short_edge": f"{PRETRAIN_MIN_SHORT_EDGE} (ChestX-ray14: PNG headers)",
            "metadata_version": METADATA_VERSION,
            "studies": "studies with a labelled findings or impression section (not the export's findings+impression); "
            "ChestX-ray14: every image, each its own study",
            "report_labels": REPORT_LABEL_RULES,
            "labels": {
                "selection": "the CheXbert labels ChestX-ray14's own labels cover: exact names, or the CheXpert "
                "labeller's mention phrases (the mapping of the VinDr / PadChest overlap label sets); not No Finding",
                "chestx-ray14": "its text-mined report labels (Finding Labels); a CheXbert label is positive (1) when "
                "any of its ChestX-ray14 labels is listed, else negative (0)",
                "mapping": {label: list(nih) for label, nih in m.CHEXBERT_FROM_NIH.items()},
            },
        }
        return Derived(table=pd.concat(frames)[DATA_COLUMNS], label_sets=label_sets, rules=rules)


class PretrainNihBraxRecipe(PretrainNihRecipe):
    # recipe pretrain-nih's datasets plus every image of BRAX (which leaves downstream), and every view in every split:
    # frontal, lateral and other (untagged). label set intersection10, BRAX's labels its spreadsheet's (the CheXpert
    # labeller on the reports, as the report label exports' CheXbert)
    name = "pretrain-nih-brax"
    no_reports = (NIH, BRAX)
    # long / short edge above this isn't a radiograph: BRAX has 9 strips 1024 px wide and 8,620 to 237,894 px tall
    # (2 of them tagged PA); CheXpert+, MIMIC-CXR and ReXGradient reach 4.38, ChestX-ray14 is all square
    max_aspect_ratio = 5

    @property
    def views(self) -> tuple[str, ...]:
        return VIEWS

    def derive(self, dataset_paths: dict[str, str], root: Path) -> Derived:
        m = _brax_dataset
        derived = super().derive(dataset_paths, root)
        path = dataset_paths[BRAX]
        brax = m.derive_brax_pretrain_images(path, views=self.views, min_short_edge=PRETRAIN_MIN_SHORT_EDGE)
        table = pd.concat([derived.table, brax.assign(dataset=BRAX)[DATA_COLUMNS]])
        sides = table[["width", "height"]]
        table = table[sides.max(axis=1) <= self.max_aspect_ratio * sides.min(axis=1)]
        derived.label_sets[self.label_set]["datasets"][BRAX] = {
            "root": "dataset",
            "path": m.METADATA_FILE,
            "reader": "brax-study-labels",
            "reader_args": {},
            "files": {m.METADATA_FILE: file_sha256(Path(path) / m.METADATA_FILE)},
        }
        rules = derived.rules
        rules["splits"] += "; all of BRAX is train (it has no official split), as RAD-DINO pretrained on it"
        rules["views"] = {
            "kept": list(self.views),
            "in": "every split of every dataset",
            "other": "a view tag that is neither frontal nor lateral, or none (BRAX's blank ViewPosition, a frontal / "
            "lateral mix)",
        }
        rules["min_short_edge"] = f"{PRETRAIN_MIN_SHORT_EDGE} (ChestX-ray14, BRAX: PNG headers)"
        rules["max_aspect_ratio"] = f"{self.max_aspect_ratio} (long / short edge, every dataset)"
        rules["studies"] += "; BRAX: every image of its spreadsheet (each has its study report's labels)"
        rules["labels"]["selection"] += "; BRAX: the same labels of its spreadsheet"
        rules["labels"]["brax"] = (
            "its spreadsheet's CheXpert labeller labels of the study report (1 / 0 / -1 / blank), per study (the same "
            "on each of its images), coded as the report label exports"
        )
        return Derived(table=table, label_sets=derived.label_sets, rules=rules)


class PretrainNihBraxFrontalRecipe(PretrainNihBraxRecipe):
    # recipe pretrain-nih-brax with only the images tagged frontal, in every split: lateral and other left out (BRAX's
    # untagged images, a frontal / lateral mix, aren't recovered); the same rules otherwise
    name = "pretrain-nih-brax-frontal"

    @property
    def views(self) -> tuple[str, ...]:
        return PRETRAIN_VIEWS


class DownstreamRecipe:
    # one downstream dataset, its labels in files under its root, nothing copied
    role = "downstream"
    name: str  # the recipe
    dataset: str
    metadata: tuple[str, ...]  # the release tables parsed, relative to the dataset root

    def metadata_files(self, name: str) -> tuple[str, ...]:
        return self.metadata

    def check(self, dataset_paths: dict[str, str]):
        if list(dataset_paths) != [self.dataset] or self.dataset not in _data_manifest.role_datasets(self.role):
            raise SystemExit(f"recipe {self.name} takes --dataset {self.dataset} only, got {sorted(dataset_paths)}")

    def copy_inputs(self, args: argparse.Namespace, dataset_paths: dict[str, str], root: Path) -> dict:
        if args.report_labels:
            raise SystemExit(f"recipe {self.name} takes no --report-labels: its labels aren't a report label export")
        return {}


# the pretraining label set the downstream label sets' overlap is defined against: SupProto MCRN's labels
OVERLAP_LABEL_SET = PretrainNihRecipe.label_set


def overlap_mapping(mapping: dict[str, str]) -> dict[str, str]:
    # an overlap label set's mapping, each label -> the OVERLAP_LABEL_SET label it maps to, checked
    unknown = set(mapping.values()) - set(_chestxray14_dataset.CHEXBERT_FROM_NIH)
    if unknown:
        raise ValueError(f"overlap labels map to {sorted(unknown)}, not {OVERLAP_LABEL_SET} labels")
    return mapping


def downstream_label_sets(dataset: str, entry: dict, overlap: dict[str, str], non_overlap: list[str]) -> dict:
    # a downstream dataset's label sets over the same source: <dataset>-overlap, <dataset>-non-overlap and their union
    # <dataset>, its own set because transfer assigns prototypes per label set
    return {
        f"{dataset}-overlap": {"label_names": list(overlap_mapping(overlap)), **entry},
        f"{dataset}-non-overlap": {"label_names": list(non_overlap), **entry},
        dataset: {"label_names": [*overlap, *non_overlap], **entry},
    }


class BraxRecipe(DownstreamRecipe):
    name = dataset = "brax"
    metadata = (_brax_dataset.METADATA_FILE,)

    def derive(self, dataset_paths: dict[str, str], root: Path) -> Derived:
        path = dataset_paths["brax"]
        table = _brax_dataset.derive_brax_images(
            path, views=PRETRAIN_VIEWS, min_short_edge=PRETRAIN_MIN_SHORT_EDGE
        ).assign(dataset="brax")
        m = _brax_dataset
        source = {
            "root": "dataset",
            "path": m.METADATA_FILE,
            "reader": "brax-spreadsheet",
            "reader_args": {},
            "files": {m.METADATA_FILE: file_sha256(Path(path) / m.METADATA_FILE)},
        }
        entry = {"key": "image_id", "coding": "chexbert", "encoding": UNCERTAIN_NEGATIVE}
        entry["datasets"] = {"brax": source}
        label_sets = downstream_label_sets("brax", entry, m.OVERLAP, m.NON_OVERLAP)
        rules = {
            "views": list(PRETRAIN_VIEWS),
            "min_short_edge": f"{PRETRAIN_MIN_SHORT_EDGE} (PNG headers)",
            "split": {
                "method": "ProtoSSL's PTB-XL stratifier over patients (_splits.stratify_groups) on the kept images",
                "classes": "the 14 spreadsheet labels (raw 1 = positive), age bins, sex; per patient the max over its "
                "images",
                "fractions": _brax_dataset.SPLIT_FRACTIONS,
                "seed": _brax_dataset.SPLIT_SEED,
                "age_bins": _splits.AGE_BINS,
            },
            "train_subsets": {
                "method": "ProtoSSL's nested subsets (_splits.nested_train_subsets): one positive per spreadsheet "
                "label held out, the rest stratified by age bin x sex",
                "sizes": list(_brax_dataset.TRAIN_SUBSET_SIZES),
                "seed": _splits.SUBSET_SEED,
            },
            "val_test": "all kept images of each patient",
            "labels": {
                "raw": "the spreadsheet's CheXpert labeller labels; positive (1) -> 1, else 0",
                "selection": ">= 10 test positives (drops Edema); not No Finding",
                "overlap": f"a {OVERLAP_LABEL_SET} label (SupProto MCRN's labels), itself",
                "overlap_mapping": m.OVERLAP,
                "non_overlap": f"not a {OVERLAP_LABEL_SET} label",
            },
        }
        return Derived(table=table[DATA_COLUMNS], label_sets=label_sets, rules=rules)


class GoogleFourFindingsRecipe(DownstreamRecipe):
    name = "google-four-findings"
    dataset = "chestx-ray14"
    metadata = (_chestxray14_dataset.METADATA_FILE,)

    def derive(self, dataset_paths: dict[str, str], root: Path) -> Derived:
        m = _chestxray14_dataset
        path = dataset_paths[self.dataset]
        table = m.derive_google_four_findings_images(
            path, views=PRETRAIN_VIEWS, min_short_edge=PRETRAIN_MIN_SHORT_EDGE
        ).assign(dataset=self.dataset)
        files = [f"{m.FOUR_FINDINGS_DIR}/{f}" for f in m.FOUR_FINDINGS_FILES.values()]
        label_sets = {
            "google-four-findings": {
                "label_names": list(m.FOUR_FINDINGS_LABELS),
                "key": "image_id",
                "coding": "binary",
                "encoding": BINARY,
                "datasets": {
                    self.dataset: {
                        "root": "dataset",
                        "path": m.FOUR_FINDINGS_DIR,
                        "reader": "google-four-findings",
                        "reader_args": {},
                        "files": {rel: file_sha256(Path(path) / rel) for rel in files},
                    }
                },
            }
        }
        rules = {
            "images": f"the images of Google's adjudicated validation and test label files ({m.FOUR_FINDINGS_DIR})",
            "views": list(PRETRAIN_VIEWS),
            "min_short_edge": f"{PRETRAIN_MIN_SHORT_EDGE} (PNG headers)",
            "split": {
                "test": "Google's test set",
                "train_val": "Google's validation patients, by ProtoSSL's PTB-XL stratifier (_splits.stratify_groups)",
                "classes": "labels (raw 1 = positive), age bins, sex; per patient the max over its images",
                "fractions": m.TRAIN_VAL_FRACTIONS,
                "seed": m.SPLIT_SEED,
                "age_bins": _splits.AGE_BINS,
            },
            "train_subsets": {
                "method": "ProtoSSL's nested subsets (_splits.nested_train_subsets): one positive per label held out, "
                "the rest stratified by age bin x sex, a stratum with < 2 rows left pooled into the largest",
                "sizes": list(m.TRAIN_SUBSET_SIZES),
                "seed": _splits.SUBSET_SEED,
            },
            "labels": "Google's adjudicated labels (3 radiologists), YES -> 1, NO -> 0",
        }
        return Derived(table=table[DATA_COLUMNS], label_sets=label_sets, rules=rules)


def kept_images_rule(order: str) -> dict:
    # `_downstream_rules.keep_first_images`, recorded
    return {
        "train": "the first image of each study",
        "val_test": "the first image of each patient",
        "first": f"{order}, then the image id",
        "applied": "after the split, before the training subsets",
    }


# `_downstream_rules.check_scorable_labels`, recorded
LABEL_SELECTION = (
    "every label whose test AUROC has a 95% CI within +-"
    f"{_downstream_rules.MAX_CI_HALF_WIDTH}, whatever its true value (Hanley and McNeil, the kept test images)"
)


class VindrRecipe(DownstreamRecipe):
    name = "vindr"
    dataset = "vindr-cxr"
    metadata = tuple(f"{_vindr_dataset.LABELS_DIR}/{f}" for f in _vindr_dataset.LABEL_FILES.values())

    def derive(self, dataset_paths: dict[str, str], root: Path) -> Derived:
        m = _vindr_dataset
        path = dataset_paths[self.dataset]
        table = m.derive_vindr_images(path, min_short_edge=PRETRAIN_MIN_SHORT_EDGE).assign(dataset=self.dataset)
        source = {
            "root": "dataset",
            "path": m.LABELS_DIR,
            "reader": "vindr-majority",
            "reader_args": {},
            "files": {rel: file_sha256(Path(path) / rel) for rel in self.metadata},
        }
        entry = {"key": "image_id", "coding": "binary", "encoding": BINARY, "datasets": {self.dataset: source}}
        label_sets = downstream_label_sets("vindr", entry, m.OVERLAP, m.NON_OVERLAP)
        rules = {
            "images": "every image of the label files; each image is its own patient and study (no patient id kept)",
            "views": "all frontal (PA by the release's data filtering, the DICOMs keep no view tag)",
            "min_short_edge": f"{PRETRAIN_MIN_SHORT_EDGE} (DICOM Rows / Columns)",
            "split": {
                "test": "the official test set",
                "train_val": "the official training images, by ProtoSSL's PTB-XL stratifier (_splits.stratify_groups)",
                "classes": "STRATIFY_LABELS (majority positives): vindr-v2's label sets",
                "class_names": m.STRATIFY_LABELS,
                "fractions": m.TRAIN_VAL_FRACTIONS,
                "seed": m.SPLIT_SEED,
            },
            "train_subsets": {
                "method": "ProtoSSL's nested subsets (_splits.nested_train_subsets): one positive per STRATIFY_LABELS "
                "label held out, the rest drawn without strata (no age or sex)",
                "sizes": list(m.TRAIN_SUBSET_SIZES),
                "seed": _splits.SUBSET_SEED,
            },
            "labels": {
                "train": f"positive when >= {m.MAJORITY} of the image's {m.READERS_PER_TRAIN_IMAGE} readers marked it",
                "test": "the consensus label",
                "overlap": f"maps to a {OVERLAP_LABEL_SET} label (SupProto MCRN's labels) by the CheXpert labeller's "
                f"mention phrases; VinDr label -> {OVERLAP_LABEL_SET} label",
                "overlap_mapping": m.OVERLAP,
                "non_overlap": f"maps to no {OVERLAP_LABEL_SET} label (Aortic enlargement: Enlarged "
                "Cardiomediastinum's 'contour')",
                "selection": LABEL_SELECTION,
                "excluded": f"{m.EXCLUDED_LABELS} (the catch-alls, and not a finding)",
            },
            "image_reader": "_cxr_image_io.read_dicom_image (decoded into the image cache)",
        }
        return Derived(table=table[DATA_COLUMNS], label_sets=label_sets, rules=rules)


class PadchestRecipe(DownstreamRecipe):
    name = dataset = "padchest"
    metadata = (_padchest_dataset.METADATA_FILE,)

    def derive(self, dataset_paths: dict[str, str], root: Path) -> Derived:
        m = _padchest_dataset
        path = dataset_paths[self.dataset]
        table = m.derive_padchest_images(
            path, views=PRETRAIN_VIEWS, min_short_edge=PRETRAIN_MIN_SHORT_EDGE
        ).assign(dataset=self.dataset)
        source = {
            "root": "dataset",
            "path": m.METADATA_FILE,
            "reader": "padchest-labels",
            "reader_args": {},
            "files": {m.METADATA_FILE: file_sha256(Path(path) / m.METADATA_FILE)},
        }
        entry = {"key": "image_id", "coding": "binary", "encoding": BINARY, "datasets": {self.dataset: source}}
        label_sets = downstream_label_sets("padchest", entry, m.OVERLAP, m.NON_OVERLAP)
        rules = {
            "images": f"MethodLabel {m.METHOD} (labelled by physicians from the reports, not by PadChest's RNN)",
            "views": list(PRETRAIN_VIEWS),
            "min_short_edge": f"{PRETRAIN_MIN_SHORT_EDGE} (PNG headers)",
            "split": {
                "method": "ProtoSSL's PTB-XL stratifier over patients (_splits.stratify_groups) on the kept images",
                "classes": "STRATIFY_LABELS (padchest-v2's label sets), age bins (study year - birth year), sex; per "
                "patient the max over its images",
                "class_names": m.STRATIFY_LABELS,
                "fractions": m.SPLIT_FRACTIONS,
                "seed": m.SPLIT_SEED,
                "age_bins": _splits.AGE_BINS,
            },
            "train_subsets": {
                "method": "ProtoSSL's nested subsets (_splits.nested_train_subsets): one positive per label of the "
                "label sets held out, the rest stratified by age bin x sex, a stratum with < 2 rows left pooled into "
                "the largest",
                "sizes": list(m.TRAIN_SUBSET_SIZES),
                "seed": _splits.SUBSET_SEED,
            },
            "kept_images": kept_images_rule("by study date"),
            "labels": {
                "raw": "1 when the term is in the image's label list (terms stripped of whitespace), else 0",
                "selection": LABEL_SELECTION,
                "excluded": f"{m.NOT_FINDINGS} (about the study, not findings)",
                "overlap": f"maps to a {OVERLAP_LABEL_SET} label (SupProto MCRN's labels): mention phrases or a "
                f"synonym of one; PadChest label -> {OVERLAP_LABEL_SET} label",
                "overlap_mapping": m.OVERLAP,
                "non_overlap": f"maps to no {OVERLAP_LABEL_SET} label (fractures, devices, vascular hilar enlargement, "
                "and the literal phrase matches pseudonodule and tuberculosis sequelae included)",
            },
        }
        return Derived(table=table[DATA_COLUMNS], label_sets=label_sets, rules=rules)


class ChexchonetRecipe(DownstreamRecipe):
    name = dataset = "chexchonet"
    metadata = (_chexchonet_dataset.METADATA_FILE,)  # and its checksum list, as every release's that has one

    def derive(self, dataset_paths: dict[str, str], root: Path) -> Derived:
        m = _chexchonet_dataset
        path = dataset_paths[self.dataset]
        table = m.derive_chexchonet_images(path).assign(dataset=self.dataset)
        source = {
            "root": "dataset",
            "path": m.METADATA_FILE,
            "reader": "chexchonet-labels",
            "reader_args": {},
            "files": {m.METADATA_FILE: file_sha256(Path(path) / m.METADATA_FILE)},
        }
        entry = {"key": "image_id", "coding": "binary", "encoding": BINARY, "datasets": {self.dataset: source}}
        rules = {
            "images": f"every image but {len(m.BLANK_IMAGES)} blank or noise ones (found by eye), each its own study",
            "blank_images_sha256": list(m.BLANK_IMAGES),
            "views": "all PA by the release's filtering, no raw view tag",
            "min_short_edge": "none: released at 224 x 224 px only",
            "split": {
                "method": "ProtoSSL's PTB-XL stratifier over patients (_splits.stratify_groups) on the kept images",
                "classes": "the labels, age bins, sex; per patient the max over its images",
                "fractions": m.SPLIT_FRACTIONS,
                "seed": m.SPLIT_SEED,
                "age_bins": _splits.AGE_BINS,
            },
            "train_subsets": {
                "method": "ProtoSSL's nested subsets (_splits.nested_train_subsets): one positive per label held out, "
                "the rest stratified by age bin x sex, a stratum with < 2 rows left pooled into the largest",
                "sizes": list(m.TRAIN_SUBSET_SIZES),
                "seed": _splits.SUBSET_SEED,
            },
            "kept_images": kept_images_rule("by cxr_time_offset"),
            "labels": {
                "raw": "the release's binary labels, from echocardiograms within 12 months of the CXR",
                "columns": m.LABELS,
                "selection": LABEL_SELECTION,
                "excluded": "composite_slvh_dlv (the union of the two)",
            },
        }
        label_sets = {"chexchonet": {"label_names": list(m.LABELS), **entry}}
        return Derived(table=table[DATA_COLUMNS], label_sets=label_sets, rules=rules)


# `_downstream_rules.exposure_order`, recorded
DICOM_ORDER = (
    "by StudyDate, then the acquisition date and time (the study's where there is no acquisition date), then the "
    "content date and time, which put a standard image before its line-enhanced copy"
)


class MidrcRecipe(DownstreamRecipe):
    name = dataset = "midrc-sccm-virus"
    metadata = (_midrc_dataset.CASES_FILE, _midrc_dataset.MANIFEST_FILE)

    def derive(self, dataset_paths: dict[str, str], root: Path) -> Derived:
        m = _midrc_dataset
        path = dataset_paths[self.dataset]
        table, left_out = m.derive_midrc_images(path, min_short_edge=PRETRAIN_MIN_SHORT_EDGE)
        source = {
            "root": "dataset",
            "path": m.CASES_FILE,
            "reader": "midrc-conditions",
            "reader_args": {},
            "files": {m.CASES_FILE: file_sha256(Path(path) / m.CASES_FILE)},
        }
        entry = {"key": "patient_id", "coding": "binary", "encoding": BINARY, "datasets": {self.dataset: source}}
        rules = {
            "images": "CR and DX chest images, 16-bit grayscale, without dual-energy bone and soft-tissue images",
            "left_out": left_out,
            "views": "frontal: ViewPosition, or none and no other view in the series and study descriptions; "
            f"{len(_midrc_image_lists.LATERAL_IMAGES)} laterals tagged PA left out (found by eye)",
            "min_short_edge": f"{PRETRAIN_MIN_SHORT_EDGE} (DICOM Rows / Columns)",
            "pixels": f"{len(_midrc_image_lists.INVERTED_IMAGES)} images shown inverted by their headers (found by eye) "
            "are inverted back by the image reader",
            "min_age": m.MIN_AGE,
            "age": f"the case table's, else the DICOMs', else {m.UNKNOWN_AGE} (likely hidden for being over 89)",
            "split": {
                "method": "ProtoSSL's PTB-XL stratifier over cases (_splits.stratify_groups) on the kept images",
                "classes": "the label set's conditions, age bins, sex; per case the max over its images",
                "fractions": m.SPLIT_FRACTIONS,
                "seed": m.SPLIT_SEED,
                "age_bins": _splits.AGE_BINS,
            },
            "train_subsets": {
                "method": "ProtoSSL's nested subsets (_splits.nested_train_subsets): one positive per condition held "
                "out, the rest stratified by age bin x sex, a stratum with < 2 rows left pooled into the largest",
                "sizes": list(m.TRAIN_SUBSET_SIZES),
                "seed": _splits.SUBSET_SEED,
            },
            "kept_images": kept_images_rule(DICOM_ORDER),
            "labels": {
                "raw": "1 when the case table lists the condition for the case, else 0 (ASSUMED absent: the portal "
                "stores no negatives)",
                "selection": LABEL_SELECTION,
                "excluded": f"{m.EXCLUDED_CONDITIONS} (the registry's entry criterion, not a comorbidity)",
            },
        }
        label_sets = {"midrc-sccm-virus": {"label_names": list(m.CONDITIONS), **entry}}
        return Derived(table=table.assign(dataset=self.dataset)[DATA_COLUMNS], label_sets=label_sets, rules=rules)


class NysbuRecipe(DownstreamRecipe):
    name = dataset = "covid-19-ny-sbu"
    metadata = (_nysbu_dataset.CLINICAL_FILE,)

    def derive(self, dataset_paths: dict[str, str], root: Path) -> Derived:
        m = _nysbu_dataset
        path = dataset_paths[self.dataset]
        table, left_out = m.derive_nysbu_images(path, min_short_edge=PRETRAIN_MIN_SHORT_EDGE)
        source = {
            "root": "dataset",
            "path": m.CLINICAL_FILE,
            "reader": "ny-sbu-comorbidities",
            "reader_args": {},
            "files": {m.CLINICAL_FILE: file_sha256(Path(path) / m.CLINICAL_FILE)},
        }
        entry = {"key": "patient_id", "coding": "binary", "encoding": BINARY, "datasets": {self.dataset: source}}
        rules = {
            "images": "CR and DX chest images of the patients whose comorbidities (all of `columns`) are known",
            "left_out": left_out,
            "views": "frontal by ViewPosition",
            "min_short_edge": f"{PRETRAIN_MIN_SHORT_EDGE} (DICOM Rows / Columns)",
            "min_age": m.MIN_AGE,
            "split": {
                "method": "ProtoSSL's PTB-XL stratifier over patients (_splits.stratify_groups) on the images not left "
                "out",
                "classes": "every comorbidity of `columns`, age bins, sex; per patient the max over its images",
                "fractions": m.SPLIT_FRACTIONS,
                "seed": m.SPLIT_SEED,
                "age_bins": _splits.AGE_BINS,
            },
            "train_subsets": {
                "method": "ProtoSSL's nested subsets (_splits.nested_train_subsets): one positive per label held out, "
                "the rest stratified by age bin x sex, a stratum with < 2 rows left pooled into the largest",
                "sizes": list(m.TRAIN_SUBSET_SIZES),
                "seed": _splits.SUBSET_SEED,
            },
            "kept_images": kept_images_rule(DICOM_ORDER),
            "labels": {
                "raw": "the clinical table's comorbidities, abstracted from the chart: Yes (heart failure: HFpEF or "
                "HFrEF) -> 1, No -> 0",
                "columns": m.COMORBIDITIES,
                "selection": LABEL_SELECTION,
            },
        }
        label_sets = {self.dataset: {"label_names": list(m.LABELS), **entry}}
        return Derived(table=table.assign(dataset=self.dataset)[DATA_COLUMNS], label_sets=label_sets, rules=rules)


RECIPES = {
    "pretrain": PretrainRecipe(),
    "pretrain-nih": PretrainNihRecipe(),
    "pretrain-nih-brax": PretrainNihBraxRecipe(),
    "pretrain-nih-brax-frontal": PretrainNihBraxFrontalRecipe(),
    "brax": BraxRecipe(),
    "google-four-findings": GoogleFourFindingsRecipe(),
    "vindr": VindrRecipe(),
    "padchest": PadchestRecipe(),
    "chexchonet": ChexchonetRecipe(),
    "midrc-sccm-virus": MidrcRecipe(),
    "covid-19-ny-sbu": NysbuRecipe(),
}


def label_counts(derived: Derived, table: pd.DataFrame, dataset_paths: dict[str, str], root: Path) -> dict:
    """
    reads every label set as runs do and checks that each image has a row
    :returns: label set -> dataset -> split -> label -> {positive, uncertain (raw -1), unknown (target)} images
    """
    out = {}
    for name, entry in derived.label_sets.items():
        validate_label_set(name, entry, sorted(dataset_paths))
        for dataset, path in dataset_paths.items():
            kwargs = dict(manifest_root=str(root), dataset_path=path)
            rows = table[table["dataset"] == dataset]
            targets = read_label_set(entry, dataset, **kwargs)
            missing = ~rows[entry["key"]].isin(targets.index)
            if missing.any():
                raise ValueError(f"label set {name} has no labels for {int(missing.sum())} {dataset} images")
            targets = targets.loc[rows[entry["key"]]].set_axis(rows.index)
            raw = read_raw_labels(entry, dataset, **kwargs).loc[rows[entry["key"]]].set_axis(rows.index)
            for split, idx in rows.groupby("split").groups.items():
                out.setdefault(name, {}).setdefault(dataset, {})[split] = {
                    label: {
                        "positive": int((targets.loc[idx, label] == 1).sum()),
                        "uncertain": int((raw.loc[idx, label] == -1).sum()),
                        "unknown": int((targets.loc[idx, label] == UNKNOWN_LABEL).sum()),
                    }
                    for label in entry["label_names"]
                }
    return out


def counts(table: pd.DataFrame) -> dict:
    out = {}
    for (name, split), g in table.groupby(["dataset", "split"]):
        out.setdefault(name, {})[split] = {
            "images": len(g),
            "studies": int(g["study_id"].nunique()),
            "patients": int(g["patient_id"].nunique()),
        }
    for name, g in table.groupby("dataset"):
        sizes = sorted(int(n) for n in g["train_subset"].dropna().unique())
        if sizes:
            out[name]["train_subsets"] = {str(n): int((g["train_subset"] <= n).sum()) for n in sizes}
    return out


def derive(recipe, dataset_paths: dict[str, str], root: Path) -> tuple[bytes, Derived, dict]:
    # data.csv's bytes, the derivation and its counts, from the manifest (or staging) directory root
    derived = recipe.derive(dataset_paths, root)
    data = data_table_bytes(derived.table)
    table = read_data_table(io.BytesIO(data))  # typed as runs read it
    stats = {"images": counts(table), "labels": label_counts(derived, table, dataset_paths, root)}
    return data, derived, stats


def build(args: argparse.Namespace, dataset_paths: dict[str, str]):
    version = code_version()
    if version["dirty"] is not False and not args.allow_dirty:
        raise SystemExit(f"refusing to build: the checkout isn't a clean git tree ({version}), see --allow-dirty")
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists, a data manifest is never overwritten")
    recipe = RECIPES[args.recipe]
    recipe.check(dataset_paths)
    tmp = out.parent / f".{out.name}.{os.getpid()}.tmp"
    tmp.mkdir(parents=True)

    inputs = recipe.copy_inputs(args, dataset_paths, tmp)
    data, derived, stats = derive(recipe, dataset_paths, tmp)
    (tmp / DATA_FILE).write_bytes(data)
    table = read_data_table(tmp / DATA_FILE)
    provenance = {
        "format": DATA_MANIFEST_FORMAT,
        "name": out.name,
        "role": recipe.role,
        "recipe": args.recipe,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "command": sys.argv,
        "code": {
            **version,
            # the commit slurm/job.sh checked out, a cross-check of the git query
            "job_commit": os.environ.get("PROTOSSL_RAD_COMMIT"),
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "datasets": {
            name: {"dataset_path": path, "release_files": release_files(recipe, name, path)}
            for name, path in dataset_paths.items()
        },
        "inputs": inputs,
        "rules": derived.rules,
        "label_sets": derived.label_sets,
        "image_set_sha256": image_set_sha256(table),
        "counts": stats,
        "files": {str(p.relative_to(tmp)): file_sha256(p) for p in sorted(tmp.rglob("*")) if p.is_file()},
    }
    data = (json.dumps(provenance, indent=2) + "\n").encode()
    (tmp / PROVENANCE_FILE).write_bytes(data)
    for p in tmp.rglob("*"):
        if p.is_file():
            p.chmod(0o444)
    os.rename(tmp, out)
    print(json.dumps(stats["images"], indent=2))
    print(f"built {out}: {len(table)} images, image set sha256 {provenance['image_set_sha256']}")
    print(f"provenance.json sha256 (the manifest's identity, recorded by runs): {hashlib.sha256(data).hexdigest()}")


def verify(args: argparse.Namespace, dataset_paths: dict[str, str]):
    root = Path(args.manifest)
    provenance = read_provenance(root)
    recipe = RECIPES[provenance["recipe"]]
    if set(dataset_paths) != set(provenance["datasets"]):
        raise SystemExit(f"--dataset must name exactly {sorted(provenance['datasets'])}")
    failures = []
    for rel, sha in provenance["files"].items():
        if file_sha256(root / rel) != sha:
            failures.append(f"{rel} differs from its recorded checksum")
    for name, path in dataset_paths.items():
        if release_files(recipe, name, path) != provenance["datasets"][name]["release_files"]:
            failures.append(f"{name}'s release files differ from those the manifest was built from")
    current = code_version()
    print(f"built at {provenance['code']['commit']}, verifying at {current['commit']} (dirty: {current['dirty']})")
    data, derived, stats = derive(recipe, dataset_paths, root)
    if data != (root / DATA_FILE).read_bytes():
        failures.append(f"re-derived {DATA_FILE} differs")
    for key, value in (("label_sets", derived.label_sets), ("rules", derived.rules), ("counts", stats)):
        if json.loads(json.dumps(value)) != provenance[key]:
            failures.append(f"re-derived {key} differ")
    for failure in failures:
        print(f"FAIL: {failure}")
    if failures:
        raise SystemExit(1)
    print(f"{root}: OK, {len(derived.table)} images reproduced")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("build", "verify"):
        p = sub.add_parser(command)
        p.add_argument(
            "--dataset",
            nargs=2,
            action="append",
            required=True,
            metavar=("NAME", "PATH"),
            help="dataset name and full path to its root, repeat for each",
        )
        if command == "build":
            p.add_argument("--recipe", required=True, choices=sorted(RECIPES))
            p.add_argument(
                "--report-labels",
                nargs=2,
                action="append",
                metavar=("NAME", "PATH"),
                help="pretrain recipes: dataset name and full path to its "
                "directory of the report label export, for every --dataset with reports",
            )
            p.add_argument("--out", required=True, help="data manifest directory to create, must not exist")
            p.add_argument("--allow-dirty", action="store_true", help="build from an unclean checkout (testing)")
        else:
            p.add_argument("manifest", help="full path to the data manifest directory")
    args = parser.parse_args()
    dataset_paths = dict(args.dataset)
    (build if args.command == "build" else verify)(args, dataset_paths)
