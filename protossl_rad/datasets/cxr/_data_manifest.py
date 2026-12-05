"""
A data manifest is the single point of truth for a run's data: which images, their patients, studies, splits,
nested training subsets and label targets. Runs read only the manifest and the image files, never the source datasets'
metadata, so the same manifest gives the same data whatever the code or library versions. It is a never-modified
directory, built and verified by `protossl_rad.tools.build_data_manifest` (see docs/data-manifests.md):

    <root>/data.csv         one row per image: DATA_COLUMNS, then one int column per label (the targets), sorted by
                            dataset and image_id
    <root>/sources/...      inputs that aren't part of a source dataset release (e.g. a report label export); release
                            files are never copied, provenance records their sha256
    <root>/provenance.json  role, label names, rules, inputs, code version, counts, checksums of every other file

A run pins the sha256 of data.csv (`open_data_manifest`) and records it in its outputs.
"""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import ConcatDataset

from ...defines import SPLIT_T, UNKNOWN_LABEL
from .._utils import validate_label_subset
from ._base_cxr_dataset import BaseCXRDataset, with_ids

DATA_MANIFEST_FORMAT = "protossl-rad-data-manifest-v1"
DATA_FILE = "data.csv"
PROVENANCE_FILE = "provenance.json"
SOURCES_DIR = "sources"
# rel_path is relative to the dataset root a run is given; width and height are the source image's size (pixels);
# train_subset is the smallest nested training subset (see `_splits.nested_train_subsets`) the image is in, blank for
# images in none (and outside train)
DATA_COLUMNS = [
    "dataset",
    "image_id",
    "patient_id",
    "study_id",
    "split",
    "view_raw",
    "view",
    "rel_path",
    "width",
    "height",
    "train_subset",
]
INT_COLUMNS = ["width", "height"]
SPLITS = ("train", "val", "test")
VIEWS = ("frontal", "lateral", "other")
LABEL_VALUES = (0, 1, UNKNOWN_LABEL)
# the label set images.csv of protossl-rad before data manifests (mcr-v1): a manifest's image identity is the sha256
# of these columns in that file's format, so runs on another manifest of the same images can be checked against it
IMAGE_SET_COLUMNS = ["dataset", "image_id", "study_id", "split"]
# used for self-supervised pretraining, downstream datasets must never be added here
PRETRAIN_DATASETS = ["chexpertplus", "mimic-cxr", "rexgradient"]
# downstream transfer only, never used in pretraining: their own train / val / test splits and image labels
DOWNSTREAM_DATASETS: list[str] = ["brax"]


def role_datasets(role: str) -> list[str]:
    # the datasets a manifest of this role may list; looked up on each call (tests register toy datasets)
    if role == "pretrain":
        return PRETRAIN_DATASETS
    if role == "downstream":
        return DOWNSTREAM_DATASETS
    raise ValueError(f"unknown data manifest role {role}, expected pretrain or downstream")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def table_bytes(df: pd.DataFrame) -> bytes:
    # the csv bytes written and checksummed, so a re-derived table compares byte for byte
    return df.to_csv(index=False, lineterminator="\n").encode()


def image_set_sha256(table: pd.DataFrame) -> str:
    images = table[IMAGE_SET_COLUMNS].astype(str).sort_values(["dataset", "image_id"]).reset_index(drop=True)
    return hashlib.sha256(table_bytes(images)).hexdigest()


def validate_table(table: pd.DataFrame, label_names: Sequence[str]) -> None:
    # a typed data table (`data_table_bytes` / `read_data_table`): its columns, order, ids and values
    columns = DATA_COLUMNS + list(label_names)
    if list(table.columns) != columns:
        raise ValueError(f"data table has columns {list(table.columns)}, expected {columns}")
    for c in DATA_COLUMNS:
        if c not in INT_COLUMNS + ["train_subset", "view_raw"] and (table[c].isna() | (table[c] == "")).any():
            raise ValueError(f"data table has blank {c} values")
    if table.duplicated(["dataset", "image_id"]).any():
        raise ValueError("data table lists an image twice")
    keys = list(zip(table["dataset"], table["image_id"]))
    if keys != sorted(keys):
        raise ValueError("data table isn't sorted by dataset and image_id")
    for c, allowed in (("split", SPLITS), ("view", VIEWS)):
        if not set(table[c]) <= set(allowed):
            raise ValueError(f"data table has {c} values {sorted(set(table[c]) - set(allowed))}")
    if (table[INT_COLUMNS] <= 0).any(axis=None):
        raise ValueError("data table has non-positive image sizes")
    subset = table["train_subset"]
    if (subset.notna() & (table["split"] != "train")).any():
        raise ValueError("data table has a train_subset outside the train split")
    if (subset.dropna() <= 0).any():
        raise ValueError("data table has non-positive train_subset sizes")
    for label in label_names:
        if not set(table[label]) <= set(LABEL_VALUES):
            raise ValueError(f"data table label {label} has values {sorted(set(table[label]) - set(LABEL_VALUES))}")


def data_table_bytes(table: pd.DataFrame, label_names: Sequence[str]) -> bytes:
    """
    the canonical data.csv bytes of a table: DATA_COLUMNS then the labels, sorted by dataset and image_id
    :param table: one row per image, str id columns, int width / height / labels, train_subset int or missing
    """
    table = table[DATA_COLUMNS + list(label_names)].copy()
    table[INT_COLUMNS + list(label_names)] = table[INT_COLUMNS + list(label_names)].astype(int)
    table["train_subset"] = table["train_subset"].astype("Int64")
    table["view_raw"] = table["view_raw"].fillna("")
    table = table.sort_values(["dataset", "image_id"]).reset_index(drop=True)
    validate_table(table, label_names)
    return table_bytes(table)


def read_data_table(path: str | Path, label_names: Sequence[str]) -> pd.DataFrame:
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != DATA_COLUMNS + list(label_names):
        raise ValueError(f"{path} has columns {list(table.columns)}, expected {DATA_COLUMNS + list(label_names)}")
    table[INT_COLUMNS + list(label_names)] = table[INT_COLUMNS + list(label_names)].astype(int)
    subset = table["train_subset"]
    table["train_subset"] = pd.to_numeric(subset.where(subset != "")).astype("Int64")
    validate_table(table, label_names)
    return table


def read_provenance(root: str | Path) -> dict:
    with open(Path(root) / PROVENANCE_FILE) as f:
        provenance = json.load(f)
    if provenance.get("format") != DATA_MANIFEST_FORMAT:
        raise ValueError(f"{root} is not a {DATA_MANIFEST_FORMAT} data manifest (format {provenance.get('format')})")
    return provenance


@dataclass(frozen=True, eq=False)
class DataManifest:
    root: str
    sha256: str  # of data.csv, what runs pin and record
    role: str  # pretrain or downstream
    label_names: list[str]
    datasets: list[str]  # the datasets it lists, sorted
    image_set_sha256: str  # its images' identity (IMAGE_SET_COLUMNS)
    provenance: dict = field(repr=False)
    table: pd.DataFrame = field(repr=False)  # data.csv, typed. callers must not modify it

    @property
    def train_subset_sizes(self) -> list[int]:
        return sorted(int(n) for n in self.table["train_subset"].dropna().unique())


def open_data_manifest(root: str, sha256: str) -> DataManifest:
    """
    :param root: full path to the data manifest directory
    :param sha256: the checksum of its data.csv, as recorded by the run's config
    """
    if not sha256:
        raise ValueError("a data manifest is opened by its data.csv sha256")
    provenance = read_provenance(root)
    data_file = Path(root) / DATA_FILE
    actual = file_sha256(data_file)
    if actual != provenance["files"][DATA_FILE]:
        raise ValueError(f"{data_file} doesn't match the checksum in its provenance")
    if actual != sha256:
        raise ValueError(f"{data_file} has sha256 {actual}, expected {sha256}")
    role = provenance["role"]
    label_names = list(provenance["label_names"])
    table = read_data_table(data_file, label_names)
    datasets = sorted(set(table["dataset"]))
    if datasets != sorted(provenance["datasets"]):
        raise ValueError(f"{data_file} lists {datasets}, its provenance {sorted(provenance['datasets'])}")
    allowed = role_datasets(role)
    if not set(datasets) <= set(allowed):
        raise ValueError(f"a {role} manifest can't list {sorted(set(datasets) - set(allowed))}, expected {allowed}")
    image_set = image_set_sha256(table)
    if image_set != provenance["image_set_sha256"]:
        raise ValueError(f"{root}'s image set doesn't match the image_set_sha256 in its provenance")
    return DataManifest(
        root=str(root),
        sha256=actual,
        role=role,
        label_names=label_names,
        datasets=datasets,
        image_set_sha256=image_set,
        provenance=provenance,
        table=table,
    )


class ManifestCXRDataset(BaseCXRDataset):
    """
    one dataset's images of one split of a data manifest, with the manifest's labels (`labels` / `label_names`, None
    if it has none). nothing is filtered or derived from the source dataset: its root only locates the image files
    """

    def __init__(
        self,
        *,  # enforce kwargs
        manifest: DataManifest,
        name: str,
        dataset_path: str,
        split: SPLIT_T,
        transform: Callable | None = None,
        as_rgb: bool = True,
        use_cache: bool = True,
        build_cache: bool = False,
        train_subset: int | None = None,
        label_subset: Sequence[str] | None = None,
    ):
        """
        :param name: a dataset the manifest lists, also the image cache's subdirectory
        :param dataset_path: full path to the root of that source dataset
        :param train_subset: optional size of a nested training subset (one of `manifest.train_subset_sizes`), train
            split only
        :param label_subset: optional subset of the manifest's labels to keep, in this order
        """
        if name not in manifest.datasets:
            raise ValueError(f"{manifest.root} lists no {name} images, it has {manifest.datasets}")
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        self.name = name
        # every image of the dataset in the manifest, so the ids don't depend on the split or subset
        rows = with_ids(manifest.table[manifest.table["dataset"] == name])
        mask = rows["split"] == split
        if train_subset is not None:
            if split != "train":
                raise ValueError(f"train_subset is for the train split, got {split}")
            if train_subset not in manifest.train_subset_sizes:
                raise ValueError(f"train_subset must be one of {manifest.train_subset_sizes}, got {train_subset}")
            mask &= (rows["train_subset"] <= train_subset).fillna(False).astype(bool)
        df = rows[mask].reset_index(drop=True)
        label_names = list(label_subset) if label_subset is not None else list(manifest.label_names)
        validate_label_subset(label_names, manifest.label_names)
        self.label_names = label_names or None
        self.labels = torch.tensor(df[label_names].to_numpy(dtype=int), dtype=torch.long) if label_names else None
        self._load(
            df=df,
            dataset_path=dataset_path,
            split=split,
            transform=transform,
            as_rgb=as_rgb,
            use_cache=use_cache,
            build_cache=build_cache,
        )


def make_manifest_dataset(
    manifest: DataManifest,
    *,  # enforce kwargs
    dataset_paths: Mapping[str, str],
    split: SPLIT_T,
    **kwargs,
) -> ConcatDataset:
    """
    :param dataset_paths: dataset name -> full path to the root of that source dataset, exactly the manifest's
        datasets; the parts of the returned dataset are in this order
    :param kwargs: `ManifestCXRDataset`'s (transform, train_subset, label_subset, cache options)
    """
    if sorted(dataset_paths) != manifest.datasets:
        raise ValueError(f"{manifest.root} lists {manifest.datasets}, got dataset paths for {sorted(dataset_paths)}")
    return ConcatDataset(
        [
            ManifestCXRDataset(manifest=manifest, name=name, dataset_path=path, split=split, **kwargs)
            for name, path in dataset_paths.items()
        ]
    )
