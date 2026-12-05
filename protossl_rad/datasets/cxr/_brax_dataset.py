import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
import torch

from ...defines import SPLIT_T, VIEW_T, canonical_view
from .._utils import read_image_sizes, validate_label_subset
from ._base_cxr_dataset import BaseCXRDataset
from ._chexpertplus_dataset import encode_chexbert
from ._report_labels import CHEXBERT_LABELS
from ._splits import age_bin, nested_train_subsets, stratify_groups

# BRAX (Brazilian labeled chest x-ray dataset, PhysioNet): one row per image, with the study's 14 CheXpert labels
# (CheXpert labeler on the reports: 1 / 0 / -1 uncertain / blank not mentioned), the DICOM ViewPosition, patient age
# (years, "85 or more") and sex. images at
#   <root>/images/id_<patient>/Study_<uid>/Series_<uid>/image-<uid>.png (8-bit, long edge 1024)
# ViewPosition is blank for ~27% of images, a mix of frontal and lateral, so they are "other" (not frontal)
METADATA_FILE = "master_spreadsheet_update.csv"
# BRAX has no official split. as ProtoSSL's ECG datasets without one (see `_splits`): patients split by its PTB-XL
# stratifier on the labels (positive = 1), age bins and sex of their frontal images (the images downstream uses), so
# their prevalence is about the same in every split. a larger test split than ProtoSSL's 0.7 / 0.1 / 0.2 for the rare
# labels' test positives (Edema has 9 positive frontal images in all of BRAX). val and test keep all of a patient's
# frontal images (ProtoSSL kept the first record per patient). patients without frontal images (never loaded with
# views=["frontal"]) are split by a hash of their id. depends only on the spreadsheet
SPLIT_FRACTIONS = {"train": 0.5, "val": 0.1, "test": 0.4}
SPLIT_SEED = 0
# ProtoSSL's nested training subsets (`nested_train_subsets`) of the frontal training images: powers of 2 from 256
# below the full split (9,575 images)
TRAIN_SUBSET_SIZES = (8192, 4096, 2048, 1024, 512, 256)


def patient_split(patient_id: str) -> SPLIT_T:
    # a fixed function of the id: buckets of 100 by SPLIT_FRACTIONS
    bucket = int.from_bytes(hashlib.sha256(patient_id.encode("utf-8")).digest()[:8], "big") % 100
    end = 0.0
    for split, fraction in SPLIT_FRACTIONS.items():
        end += 100 * fraction
        if bucket < end:
            return split
    return split


def _frontal(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["view_raw"].map(canonical_view) == "frontal"]


def stratified_patient_splits(images: pd.DataFrame, positives: pd.DataFrame) -> pd.Series:
    """
    :param images: the images used (patient_id, age, sex columns)
    :param positives: (images, labels) bool, row-aligned with images
    :returns: patient_id -> split, for the images' patients
    """
    classes = pd.concat(
        [
            positives.set_axis(images.index),
            pd.get_dummies(age_bin(images["age"]), prefix="age"),
            pd.get_dummies(images["sex"], prefix="sex"),
        ],
        axis=1,
    )
    membership = classes.groupby(images["patient_id"]).max().sort_index()
    sizes = images.groupby("patient_id").size().loc[membership.index]
    splits = stratify_groups(membership.to_numpy(), sizes.to_numpy(), SPLIT_FRACTIONS, seed=SPLIT_SEED)
    return pd.Series(splits, index=membership.index)


def _image_ids(png_path: pd.Series) -> pd.Series:
    # images/id_<patient>/Study_<uid>/Series_<uid>/image-<uid>.png -> image-<uid>
    return png_path.str.removesuffix(".png").str.split("/").str[4]


def read_brax_labels(path: str) -> pd.DataFrame:
    """
    the spreadsheet's raw labels, a data manifest label set reader (`_manifest_labels`)
    :param path: full path to the release's METADATA_FILE
    :returns: one row per image (image_id index), `CHEXBERT_LABELS` columns: 1 / 0 / -1 uncertain / NaN not mentioned
    """
    raw = pd.read_csv(path, index_col=0, dtype={"PngPath": str})
    return raw[CHEXBERT_LABELS].astype(float).set_axis(_image_ids(raw["PngPath"]).rename("image_id"))


def get_brax_metadata(dataset_path: str) -> pd.DataFrame:
    """
    one row per image: the `BaseCXRDataset` columns, age (int, "85 or more" -> 85), sex and one int column per label
    (`encode_chexbert`). not cached: one small csv file
    """
    raw = pd.read_csv(Path(dataset_path) / METADATA_FILE, index_col=0, dtype={"PatientID": str, "PngPath": str})
    parts = raw["PngPath"].str.removesuffix(".png").str.split("/", expand=True)
    assert (parts[0] == "images").all() and (parts[1] == raw["PatientID"]).all()
    age = pd.to_numeric(raw["PatientAge"].replace("85 or more", "85"), errors="raise")
    df = pd.DataFrame(
        {
            "image_id": parts[4],
            "patient_id": raw["PatientID"],
            # an accession number can belong to two patients, the study directory can't
            "study_id": parts[2],
            "view_raw": raw["ViewPosition"],
            "rel_path": raw["PngPath"],
            "age": age.astype(int),
            "sex": raw["PatientSex"],
            **encode_chexbert(raw),
        }
    )
    frontal = _frontal(df)
    out = stratified_patient_splits(frontal, frontal[CHEXBERT_LABELS] == 1)
    others = df.loc[~df["patient_id"].isin(out.index), "patient_id"].drop_duplicates()
    out = pd.concat([out, pd.Series(others.map(patient_split).to_numpy(), index=others.to_numpy())])
    df["split"] = df["patient_id"].map(out)
    # as ProtoSSL: every label has a positive in every split
    frontal = _frontal(df)
    positives = (frontal[CHEXBERT_LABELS] == 1).groupby(frontal["split"]).sum()
    assert (positives > 0).all(axis=None), positives
    return df


def train_subsets(df: pd.DataFrame) -> dict[int, pd.Index]:
    # TRAIN_SUBSET_SIZES -> image ids of the frontal training images, df = `get_brax_metadata`
    train = _frontal(df)
    train = train[train["split"] == "train"].sort_values("image_id").set_index("image_id")
    strata = age_bin(train["age"]).astype(str) + "_" + train["sex"]
    return nested_train_subsets(train[CHEXBERT_LABELS], strata, TRAIN_SUBSET_SIZES)


def read_brax_images(dataset_path: str) -> pd.DataFrame:
    # one row per image of the spreadsheet: image_id, patient_id, study_id, view_raw, view, rel_path, age (int,
    # "85 or more" -> 85), sex
    raw = pd.read_csv(Path(dataset_path) / METADATA_FILE, index_col=0, dtype={"PatientID": str, "PngPath": str})
    parts = raw["PngPath"].str.removesuffix(".png").str.split("/", expand=True)
    assert (parts[0] == "images").all() and (parts[1] == raw["PatientID"]).all()
    age = pd.to_numeric(raw["PatientAge"].replace("85 or more", "85"), errors="raise")
    df = pd.DataFrame(
        {
            "image_id": parts[4],
            "patient_id": raw["PatientID"],
            # an accession number can belong to two patients, the study directory can't
            "study_id": parts[2],
            "view_raw": raw["ViewPosition"].fillna(""),
            "rel_path": raw["PngPath"],
            "age": age.astype(int),
            "sex": raw["PatientSex"],
        }
    ).reset_index(drop=True)
    df["view"] = df["view_raw"].map(canonical_view)
    assert df["image_id"].is_unique
    return df


def derive_brax_images(dataset_path: str, *, views: Sequence[VIEW_T], min_short_edge: int) -> pd.DataFrame:
    """
    the images of a BRAX data manifest: those of the views with a short edge >= min_short_edge (PNG headers), split
    and subset over exactly these images (`stratified_patient_splits`, `nested_train_subsets`, positives = raw 1).
    every label has a positive in every split, as ProtoSSL's
    :returns: one row per image, the data manifest's DATA_COLUMNS
    """
    images = read_brax_images(dataset_path)
    images = images[images["view"].isin(views)].reset_index(drop=True)
    images["width"], images["height"] = read_image_sizes(
        [str(Path(dataset_path) / p) for p in images["rel_path"]], desc="Reading brax image sizes"
    )
    images = images[images[["width", "height"]].min(axis=1) >= min_short_edge].reset_index(drop=True)
    positives = read_brax_labels(str(Path(dataset_path) / METADATA_FILE)).loc[images["image_id"]] == 1
    positives = positives.set_axis(images.index)
    images["split"] = images["patient_id"].map(stratified_patient_splits(images, positives))
    per_split = positives.groupby(images["split"]).sum()
    if not (per_split > 0).all(axis=None) or len(per_split) != len(SPLIT_FRACTIONS):
        raise ValueError(f"a label has no positive in some split:\n{per_split}")
    train = images["split"] == "train"
    strata = age_bin(images.loc[train, "age"]).astype(str) + "_" + images.loc[train, "sex"]
    by_id = positives[train].astype(int).set_axis(images.loc[train, "image_id"])
    order = by_id.index.sort_values()
    subsets = nested_train_subsets(by_id.loc[order], strata.set_axis(by_id.index).loc[order], TRAIN_SUBSET_SIZES)
    # the smallest subset an image is in; the subsets must nest for "train_subset <= N" to select subset N
    smallest = pd.Series(pd.NA, index=images["image_id"], dtype="Int64")
    for size in sorted(subsets):
        smallest[smallest.index.isin(subsets[size]) & smallest.isna().to_numpy()] = size
    for size, ids in subsets.items():
        if set(smallest.index[(smallest <= size).fillna(False).to_numpy()]) != set(ids):
            raise ValueError(f"the training subsets don't nest at {size}")
    images["train_subset"] = smallest.to_numpy()
    return images


class BraxDataset(BaseCXRDataset):
    name = "brax"
    metadata_files = (METADATA_FILE,)

    def __init__(
        self,
        *,  # enforce kwargs
        dataset_path: str,
        split: SPLIT_T,
        views: Sequence[VIEW_T] | None = None,
        min_short_edge: int | None = None,
        transform: Callable | None = None,
        as_rgb: bool = True,
        use_cache: bool = True,
        build_cache: bool = False,
        label_subset: Sequence[str] | None = None,
        train_subset: int | None = None,
    ):
        """
        report labels (`CHEXBERT_LABELS`, the CheXpert+ label names and order: 1, 0, UNKNOWN_LABEL for uncertain, not
        mentioned = 0), always attached. min_short_edge isn't supported (no image sizes in the metadata; the frontal
        PNGs' short edges are >= 400)
        :param label_subset: optional subset of `CHEXBERT_LABELS` to keep, in this order
        :param train_subset: optional size of a nested training subset (one of `TRAIN_SUBSET_SIZES`), train split
            and frontal views only
        """
        df = get_brax_metadata(dataset_path)
        image_ids = None
        if train_subset is not None:
            if split != "train" or views is None or list(views) != ["frontal"]:
                raise ValueError(f"train_subset is for the frontal train split, got {split} {views}")
            subsets = train_subsets(df)
            if train_subset not in subsets:
                raise ValueError(f"train_subset must be one of {sorted(subsets)}, got {train_subset}")
            image_ids = set(subsets[train_subset])
        self._setup(
            full_df=df,
            dataset_path=dataset_path,
            split=split,
            views=views,
            min_short_edge=min_short_edge,
            transform=transform,
            as_rgb=as_rgb,
            use_cache=use_cache,
            build_cache=build_cache,
            image_ids=image_ids,
        )
        self.label_names = list(label_subset) if label_subset is not None else list(CHEXBERT_LABELS)
        validate_label_subset(self.label_names, CHEXBERT_LABELS)
        self.labels = torch.tensor(self._df[self.label_names].to_numpy(copy=True), dtype=torch.long)
