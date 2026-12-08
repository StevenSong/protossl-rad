"""
A data manifest is the single point of truth for a run's data: which images, their patients, studies, splits and
nested training subsets, and which files hold their labels. Runs read only the manifest, the label files of the label
set they use (if any) and the image files, never the rest of the source datasets' metadata. It is a never-modified
directory, built and verified by `protossl_rad.tools.build_data_manifest` (see docs/data-manifests.md):

    <root>/data.csv         one row per image (DATA_COLUMNS), sorted by dataset and image_id
    <root>/sources/...      inputs that aren't part of a source dataset release (e.g. a report label export); release
                            files are never copied, provenance records their sha256
    <root>/provenance.json  role, label sets (`_manifest_labels`), rules, inputs, code version, counts, checksums of
                            every other file

Its identity is the sha256 of provenance.json, which holds the checksum of every file the manifest refers to: a run
records it (`open_data_manifest`) and checks the files it reads. Labels stay raw (as their source codes them): the code
at the run's commit reads and encodes them, by the reader and encoding the label set names.
"""

import hashlib
import io
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import ConcatDataset

from ...defines import SPLIT_T
from .._utils import file_sha256, validate_label_subset
from ._base_cxr_dataset import BaseCXRDataset, with_ids
from ._cxr_image_io import image_reader
from ._manifest_labels import check_label_releases, label_set_id, read_label_set, validate_label_set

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
# the label set images.csv of protossl-rad before data manifests (mcr-v1): a manifest's image identity is the sha256
# of these columns in that file's format, so runs on another manifest of the same images can be checked against it
IMAGE_SET_COLUMNS = ["dataset", "image_id", "study_id", "split"]
# used for self-supervised pretraining, downstream datasets must never be added here
PRETRAIN_DATASETS = ["chexpertplus", "mimic-cxr", "rexgradient"]
# downstream transfer only, never used in pretraining: their own train / val / test splits and image labels
DOWNSTREAM_DATASETS: list[str] = ["brax", "chestx-ray14", "vindr-cxr", "padchest"]


def role_datasets(role: str) -> list[str]:
    # the datasets a manifest of this role may list; looked up on each call (tests register toy datasets)
    if role == "pretrain":
        return PRETRAIN_DATASETS
    if role == "downstream":
        return DOWNSTREAM_DATASETS
    raise ValueError(f"unknown data manifest role {role}, expected pretrain or downstream")


def table_bytes(df: pd.DataFrame) -> bytes:
    # the csv bytes written and checksummed, so a re-derived table compares byte for byte
    return df.to_csv(index=False, lineterminator="\n").encode()


def image_set_sha256(table: pd.DataFrame) -> str:
    images = table[IMAGE_SET_COLUMNS].astype(str).sort_values(["dataset", "image_id"]).reset_index(drop=True)
    return hashlib.sha256(table_bytes(images)).hexdigest()


def validate_table(table: pd.DataFrame) -> None:
    # a typed data table (`data_table_bytes` / `read_data_table`): its columns, order, ids and values
    if list(table.columns) != DATA_COLUMNS:
        raise ValueError(f"data table has columns {list(table.columns)}, expected {DATA_COLUMNS}")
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


def data_table_bytes(table: pd.DataFrame) -> bytes:
    """
    the canonical data.csv bytes of a table: DATA_COLUMNS, sorted by dataset and image_id
    :param table: one row per image, str id columns, int width / height, train_subset int or missing
    """
    table = table[DATA_COLUMNS].copy()
    table[INT_COLUMNS] = table[INT_COLUMNS].astype(int)
    table["train_subset"] = table["train_subset"].astype("Int64")
    table["view_raw"] = table["view_raw"].fillna("")
    table = table.sort_values(["dataset", "image_id"]).reset_index(drop=True)
    validate_table(table)
    return table_bytes(table)


def read_data_table(path: str | Path | io.BytesIO) -> pd.DataFrame:
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != DATA_COLUMNS:
        raise ValueError(f"{path} has columns {list(table.columns)}, expected {DATA_COLUMNS}")
    table[INT_COLUMNS] = table[INT_COLUMNS].astype(int)
    subset = table["train_subset"]
    table["train_subset"] = pd.to_numeric(subset.where(subset != "")).astype("Int64")
    validate_table(table)
    return table


def parse_provenance(data: bytes, root: str | Path) -> dict:
    provenance = json.loads(data)
    if provenance.get("format") != DATA_MANIFEST_FORMAT:
        raise ValueError(f"{root} is not a {DATA_MANIFEST_FORMAT} data manifest (format {provenance.get('format')})")
    return provenance


def read_provenance(root: str | Path) -> dict:
    # for inspecting and verifying a manifest; runs use `open_data_manifest`
    return parse_provenance((Path(root) / PROVENANCE_FILE).read_bytes(), root)


@dataclass(frozen=True, eq=False)
class DataManifest:
    root: str
    sha256: str  # of provenance.json, the manifest's identity, what runs record
    role: str  # pretrain or downstream
    datasets: list[str]  # the datasets it lists, sorted
    image_set_sha256: str  # its images' identity (IMAGE_SET_COLUMNS)
    label_sets: dict[str, dict] = field(repr=False)  # name -> entry, see `_manifest_labels`
    provenance: dict = field(repr=False)
    table: pd.DataFrame = field(repr=False)  # data.csv, typed. callers must not modify it

    @property
    def train_subset_sizes(self) -> list[int]:
        return sorted(int(n) for n in self.table["train_subset"].dropna().unique())

    def label_set(self, name: str) -> dict:
        if name not in self.label_sets:
            raise ValueError(f"{self.root} has no label set {name}, it has {sorted(self.label_sets)}")
        return self.label_sets[name]

    def label_set_id(self, name: str) -> str:
        # the label set's identity (its files, reader, encoding, labels), for checking that stages use the same one
        return label_set_id(self.label_set(name))


def open_data_manifest(root: str) -> DataManifest:
    """
    checks data.csv against provenance.json, not the label files: a dataset checks those of the label set it reads
    (`ManifestCXRDataset`)
    :param root: full path to the data manifest directory
    """
    data = (Path(root) / PROVENANCE_FILE).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    provenance = parse_provenance(data, root)
    data_file = Path(root) / DATA_FILE
    if file_sha256(data_file) != provenance["files"][DATA_FILE]:
        raise ValueError(f"{data_file} doesn't match the checksum in its provenance")
    role = provenance["role"]
    table = read_data_table(data_file)
    datasets = sorted(set(table["dataset"]))
    if datasets != sorted(provenance["datasets"]):
        raise ValueError(f"{data_file} lists {datasets}, its provenance {sorted(provenance['datasets'])}")
    allowed = role_datasets(role)
    if not set(datasets) <= set(allowed):
        raise ValueError(f"a {role} manifest can't list {sorted(set(datasets) - set(allowed))}, expected {allowed}")
    image_set = image_set_sha256(table)
    if image_set != provenance["image_set_sha256"]:
        raise ValueError(f"{root}'s image set doesn't match the image_set_sha256 in its provenance")
    label_sets = provenance["label_sets"]
    for name, entry in label_sets.items():
        validate_label_set(name, entry, datasets)
    return DataManifest(
        root=str(root),
        sha256=actual,
        role=role,
        datasets=datasets,
        image_set_sha256=image_set,
        label_sets=label_sets,
        provenance=provenance,
        table=table,
    )


class ManifestCXRDataset(BaseCXRDataset):
    """
    one dataset's images of one split of a data manifest, with the targets of one of its label sets (`labels` /
    `label_names`) or none. nothing is filtered from the source dataset: its root locates the image files and the label
    files that are part of its release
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
        label_set: str | None = None,
        label_subset: Sequence[str] | None = None,
        label_releases: Mapping[str, str] | None = None,
    ):
        """
        :param name: a dataset the manifest lists, also the image cache's subdirectory
        :param dataset_path: full path to the root of that source dataset
        :param train_subset: optional size of a nested training subset (one of `manifest.train_subset_sizes`), train
            split only
        :param label_set: optional name of one of the manifest's label sets: its files for this dataset are checked,
            read and encoded into the targets. None reads no labels (`labels` and `label_names` are None)
        :param label_subset: optional subset of the label set's labels to keep, in this order
        :param label_releases: label release name -> full path to its root, exactly the releases the label set reads
            (`label_releases`), none for most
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
        self.label_names = None
        self.labels = None
        if label_set is not None:
            entry = manifest.label_set(label_set)
            label_names = list(label_subset) if label_subset is not None else list(entry["label_names"])
            validate_label_subset(label_names, entry["label_names"])
            check_label_releases(label_set, entry, label_releases or {})
            # every image of the dataset, not only this split's: a label set covers all of the manifest's images
            targets = read_label_set(
                entry, name, manifest_root=manifest.root, dataset_path=dataset_path, release_paths=label_releases
            )
            missing = ~rows[entry["key"]].isin(targets.index)
            if missing.any():
                raise ValueError(
                    f"label set {label_set} has no labels for {int(missing.sum())} {name} images of {manifest.root}, "
                    f"e.g. {list(rows.loc[missing, 'image_id'][:5])}"
                )
            self.label_names = label_names
            self.labels = torch.tensor(targets.loc[df[entry["key"]], label_names].to_numpy(), dtype=torch.long)
        elif label_subset is not None or label_releases:
            raise ValueError("label_subset and label_releases need a label_set")
        self._load(
            df=df,
            dataset_path=dataset_path,
            split=split,
            transform=transform,
            as_rgb=as_rgb,
            use_cache=use_cache,
            build_cache=build_cache,
            reader=image_reader(name),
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
    :param kwargs: `ManifestCXRDataset`'s (transform, train_subset, label_set, label_subset, label_releases, cache
        options)
    """
    if sorted(dataset_paths) != manifest.datasets:
        raise ValueError(f"{manifest.root} lists {manifest.datasets}, got dataset paths for {sorted(dataset_paths)}")
    return ConcatDataset(
        [
            ManifestCXRDataset(manifest=manifest, name=name, dataset_path=path, split=split, **kwargs)
            for name, path in dataset_paths.items()
        ]
    )
