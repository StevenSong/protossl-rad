"""
A data manifest's label sets (see `_data_manifest`): named entries of its provenance's "label_sets", each the raw
labels of every dataset the manifest lists, in files the manifest refers to by sha256, plus the names of the code that
reads and encodes them:

    "label_names": [...]                  the labels, in this order
    "key": "study_id" | "image_id"        the data.csv column the label rows are keyed by
    "coding": CODINGS name                the raw values, e.g. chexbert: 1 positive, 0 negative, -1 uncertain, blank
                                          not mentioned
    "encoding": ENCODINGS name            raw values -> the targets
    "datasets": {<dataset>: {
        "root": "manifest" | "dataset" | "release"
                                          what path and files are relative to: the manifest directory (inputs that
                                          aren't part of a dataset release, under sources/), the dataset's root, or
                                          the root of a label release published apart from the dataset's images
        "release": <name>                 root release only: the label release, whose root a run is given by name
        "path": ...                       what the reader reads, a file or a directory
        "reader": READERS name, "reader_args": {...}
        "files": {<path>: <sha256>}       every file the reader reads, checked before reading
    }}

The raw labels and the run's commit reproduce the targets. An encoding's name is a fixed rule: changing what one does
needs a new name (tests pin each rule's mapping), so stages that compare label set identities never mix targets.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from ...defines import UNKNOWN_LABEL
from .._utils import file_sha256
from ._brax_dataset import read_brax_labels
from ._chestxray14_dataset import read_google_four_findings
from ._padchest_dataset import read_padchest_labels
from ._vindr_dataset import read_vindr_labels
from ._report_labels import build_report_labels


def read_labrag_report_labels(path: str, *, dataset: str) -> pd.DataFrame:
    # LaB-RAG's export directory of one dataset (`_report_labels`): per study, its findings and impression CheXbert
    # labels combined. uncached, so the code at the run's commit combines them
    return build_report_labels(path, dataset=dataset)


# reader name -> function(full path, **reader_args) -> raw labels, one row per key (study or image id), one column
# per label (at least the label set's)
READERS = {
    "labrag-report-labels": read_labrag_report_labels,
    "brax-spreadsheet": read_brax_labels,
    "google-four-findings": read_google_four_findings,
    "vindr-majority": read_vindr_labels,
    "padchest-labels": read_padchest_labels,
}
# coding name -> its raw values besides blank (NaN). binary: 1 positive, 0 negative (image labels read by radiologists)
CODINGS = {"chexbert": (1.0, 0.0, -1.0), "binary": (1.0, 0.0)}


def encode_chexbert_uncertain_negative(raw: pd.DataFrame) -> pd.DataFrame:
    # positive -> 1; negative, uncertain and not mentioned -> 0 (MCR's binary targets)
    return (raw == 1).astype(int)


def encode_binary(raw: pd.DataFrame) -> pd.DataFrame:
    # positive -> 1, negative -> 0, blank -> UNKNOWN_LABEL (a label its reader doesn't have for the image)
    return raw.fillna(UNKNOWN_LABEL).astype(int)


# encoding name -> (the coding it reads, function(raw labels) -> int targets: 1, 0, UNKNOWN_LABEL). never change what a
# name does, add a new name
ENCODINGS = {
    "chexbert-uncertain-negative": ("chexbert", encode_chexbert_uncertain_negative),
    "binary": ("binary", encode_binary),
}
KEYS = ("study_id", "image_id")
ROOTS = ("manifest", "dataset", "release")
TARGET_VALUES = (0, 1, UNKNOWN_LABEL)


def label_set_id(entry: dict) -> str:
    # sha256 of the entry's canonical JSON: its files' checksums, readers, coding, encoding, labels and key
    return hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _relative(path: str) -> bool:
    p = PurePosixPath(path)
    return not p.is_absolute() and ".." not in p.parts


def validate_label_set(name: str, entry: dict, datasets: Sequence[str]) -> None:
    # an entry's fields, before any file is read. a label set covers every dataset of its manifest
    label_names = entry["label_names"]
    if not label_names or len(set(label_names)) != len(label_names):
        raise ValueError(f"label set {name} needs distinct label names, got {label_names}")
    if entry["key"] not in KEYS:
        raise ValueError(f"label set {name} has key {entry['key']}, expected one of {KEYS}")
    if entry["coding"] not in CODINGS:
        raise ValueError(f"label set {name} has coding {entry['coding']}, expected one of {list(CODINGS)}")
    if entry["encoding"] not in ENCODINGS:
        raise ValueError(f"label set {name} has encoding {entry['encoding']}, expected one of {list(ENCODINGS)}")
    if ENCODINGS[entry["encoding"]][0] != entry["coding"]:
        raise ValueError(f"label set {name}: encoding {entry['encoding']} doesn't read {entry['coding']} labels")
    if sorted(entry["datasets"]) != sorted(datasets):
        raise ValueError(f"label set {name} covers {sorted(entry['datasets'])}, the manifest lists {sorted(datasets)}")
    for dataset, src in entry["datasets"].items():
        where = f"label set {name} {dataset}"
        if src["root"] not in ROOTS:
            raise ValueError(f"{where} has root {src['root']}, expected one of {ROOTS}")
        if (src["root"] == "release") != ("release" in src):
            raise ValueError(f"{where} names a release exactly when its root is release, got {src}")
        if src["reader"] not in READERS:
            raise ValueError(f"{where} has reader {src['reader']}, expected one of {list(READERS)}")
        files, path = src["files"], src["path"]
        if not files or not all(_relative(f) for f in [path, *files]):
            raise ValueError(f"{where} needs files and relative paths within its root, got {path} {list(files)}")
        if not all(f == path or f.startswith(path.rstrip("/") + "/") for f in files):
            raise ValueError(f"{where} lists files outside its path {path}: {list(files)}")


def label_releases(entry: dict) -> list[str]:
    # the label releases a (validated) label set entry reads, whose roots a run must be given
    return sorted({src["release"] for src in entry["datasets"].values() if src["root"] == "release"})


def check_label_releases(name: str, entry: dict, release_paths: Mapping[str, str]) -> None:
    # a run gives exactly the label releases its label set reads
    if sorted(release_paths) != label_releases(entry):
        raise ValueError(f"label set {name} reads label releases {label_releases(entry)}, got {sorted(release_paths)}")


def read_raw_labels(
    entry: dict,
    dataset: str,
    *,  # enforce kwargs
    manifest_root: str,
    dataset_path: str,
    release_paths: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """
    a dataset's raw labels of a (validated) label set entry, its files checked against their sha256 first
    :param release_paths: label release name -> full path to its root, for a label set that reads one
    :returns: one row per key, the label set's columns in order, values of its coding (NaN = blank)
    """
    src = entry["datasets"][dataset]
    if src["root"] == "release":
        if src["release"] not in (release_paths or {}):
            raise ValueError(f"{dataset}'s labels are in label release {src['release']}, its root wasn't given")
        base = Path(release_paths[src["release"]])
    else:
        base = Path(manifest_root if src["root"] == "manifest" else dataset_path)
    for rel, sha in src["files"].items():
        if file_sha256(base / rel) != sha:
            raise ValueError(f"{base / rel} differs from the label file the data manifest recorded")
    raw = READERS[src["reader"]](str(base / src["path"]), **src.get("reader_args", {}))
    missing = set(entry["label_names"]) - set(raw.columns)
    if missing:
        raise ValueError(f"{dataset}'s labels from {base / src['path']} have no {sorted(missing)}")
    if not raw.index.is_unique:
        raise ValueError(f"{dataset}'s labels from {base / src['path']} list a {entry['key']} twice")
    raw = raw[entry["label_names"]].astype(float)
    values = raw.to_numpy()
    unexpected = set(np.unique(values[~np.isnan(values)])) - set(CODINGS[entry["coding"]])
    if unexpected:
        raise ValueError(f"{dataset}'s labels have values {sorted(unexpected)}, not {entry['coding']}-coded")
    return raw


def read_label_set(
    entry: dict,
    dataset: str,
    *,  # enforce kwargs
    manifest_root: str,
    dataset_path: str,
    release_paths: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """
    :returns: a dataset's targets of a (validated) label set entry: one row per key, the label set's columns in order,
        int values of TARGET_VALUES
    """
    raw = read_raw_labels(
        entry, dataset, manifest_root=manifest_root, dataset_path=dataset_path, release_paths=release_paths
    )
    targets = ENCODINGS[entry["encoding"]][1](raw)
    assert list(targets.columns) == list(raw.columns) and targets.index.equals(raw.index)
    assert set(np.unique(targets.to_numpy())) <= set(TARGET_VALUES), np.unique(targets.to_numpy())
    return targets.astype(int)
