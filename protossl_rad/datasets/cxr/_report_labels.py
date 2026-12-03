"""
Study-level CheXbert labels of the report text, from the LaB-RAG project's label export. A dataset's export directory
(e.g. `.../labels/mimic`) holds `<section>/<labeler>/{labels.csv,manifest.json}`; `labels.csv` has a `study_id`
column and one column per label, CheXbert-coded: 1 positive, 0 negative, -1 uncertain, blank not mentioned. Only
studies with a frontal (PA/AP) image and a non-empty section are in a section's file.

The export's own `findings+impression` labels only cover studies with both sections, so the two section files are
combined here instead, over studies with either section, by the export's rule (reproduces its `findings+impression`
labels exactly where both sections exist).
"""

import hashlib
import io
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .._utils import load_cached_metadata

# the 14 CheXpert labels in CheXbert's output order
CHEXBERT_LABELS = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding",
]
NO_FINDING = "No Finding"
# a positive among the others clears No Finding (CheXpert convention: devices aren't findings)
NO_FINDING_CLEARED_BY = [label for label in CHEXBERT_LABELS if label not in {"Support Devices", NO_FINDING}]
REPORT_SECTIONS = ("findings", "impression")
REPORT_LABELER = "chexbert14"
# per label, the first of positive, uncertain, negative stated in any section wins (written lowest first)
SECTION_PRIORITY = (0.0, -1.0, 1.0)
# bump when combine_sections changes so cached label tables aren't reused
REPORT_LABELS_VERSION = 1


def combine_sections(tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """
    :param tables: per-section CheXbert labels, indexed by study id, `CHEXBERT_LABELS` columns
    :returns: CheXbert-coded labels (NaN = not mentioned) over the union of the tables' studies, sorted by study id
    """
    index = tables[0].index
    for table in tables[1:]:
        index = index.union(table.index)
    index = index.sort_values()
    values = [table.reindex(index)[CHEXBERT_LABELS].to_numpy() for table in tables]
    combined = np.full((len(index), len(CHEXBERT_LABELS)), np.nan)
    for value in SECTION_PRIORITY:
        combined[np.logical_or.reduce([v == value for v in values])] = value
    out = pd.DataFrame(combined, index=index, columns=CHEXBERT_LABELS)
    out.loc[(out[NO_FINDING_CLEARED_BY] == 1).any(axis=1), NO_FINDING] = np.nan
    return out


def read_section_manifest(labeler_dir: Path, dataset: str, section: str) -> dict:
    with open(labeler_dir / "manifest.json") as f:
        manifest = json.load(f)
    expected = {"stage": "labels", "dataset": dataset, "section": section, "labeler": REPORT_LABELER}
    config = {k: manifest["config"].get(k) for k in expected}
    if config != expected:
        raise ValueError(f"{labeler_dir} holds {config}, expected {expected}")
    return manifest


def read_section(labeler_dir: Path, sha256: str) -> pd.DataFrame:
    data = (labeler_dir / "labels.csv").read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{labeler_dir}/labels.csv doesn't match the sha256 in its manifest")
    df = pd.read_csv(io.BytesIO(data), dtype={"study_id": str})
    assert list(df.columns) == ["study_id", *CHEXBERT_LABELS], list(df.columns)
    assert df["study_id"].is_unique
    values = set(np.unique(df[CHEXBERT_LABELS].to_numpy()[~df[CHEXBERT_LABELS].isna().to_numpy()]))
    assert values <= {1.0, 0.0, -1.0}, values
    return df.set_index("study_id")


def section_dir(labels_path: str, section: str) -> Path:
    return Path(labels_path) / section / REPORT_LABELER


def section_sha256s(labels_path: str, dataset: str) -> dict[str, str]:
    # section -> its labels.csv checksum as recorded in its manifest (whose config is checked)
    return {
        section: read_section_manifest(section_dir(labels_path, section), dataset, section)["outputs"]["labels.csv"]
        for section in REPORT_SECTIONS
    }


def build_report_labels(labels_path: str, *, dataset: str) -> pd.DataFrame:
    # `get_report_labels` without the cache: reads and checks every section file
    sha256s = section_sha256s(labels_path, dataset)
    tables = [read_section(section_dir(labels_path, section), sha256s[section]) for section in REPORT_SECTIONS]
    return combine_sections(tables)


def get_report_labels(labels_path: str, *, dataset: str, cache_name: str) -> pd.DataFrame:
    """
    :param labels_path: full path to the dataset's export directory (holding `findings/` and `impression/`)
    :param dataset: the export's name for the dataset (checked against the manifests), e.g. `"mimic"`
    :param cache_name: cache subdirectory, the dataset's `BaseCXRDataset.name`
    :returns: CheXbert-coded labels (1 / 0 / -1, NaN = not mentioned in either section) indexed by study id
    """
    sha256s = section_sha256s(labels_path, dataset)
    # keyed on the label files' checksums, not their path: the labels are read from different copies (NFS share,
    # local copy) and the cache is copied between nodes
    key = "_".join(f"{section}:{sha256s[section]}" for section in REPORT_SECTIONS)
    df = load_cached_metadata(
        name=cache_name,
        build_fn=lambda: build_report_labels(labels_path, dataset=dataset).rename_axis("study_id").reset_index(),
        content_key=f"report-labels-v{REPORT_LABELS_VERSION}_{dataset}_{REPORT_LABELER}_{key}",
    )
    df = df.set_index("study_id")[CHEXBERT_LABELS]
    return df.replace("", np.nan).astype(float)


def encode_report_labels(raw: pd.DataFrame) -> pd.DataFrame:
    # binary targets: positive -> 1; negative, uncertain and not mentioned -> 0
    return (raw[CHEXBERT_LABELS] == 1).astype(int)
