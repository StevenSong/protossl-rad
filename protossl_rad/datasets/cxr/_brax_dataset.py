import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
import torch

from ...defines import SPLIT_T, VIEW_T, canonical_view
from .._utils import validate_label_subset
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


def stratified_patient_splits(df: pd.DataFrame) -> pd.Series:
    # patient_id -> split, df = the metadata's image rows
    frontal = _frontal(df)
    classes = pd.concat(
        [
            frontal[CHEXBERT_LABELS] == 1,
            pd.get_dummies(age_bin(frontal["age"]), prefix="age"),
            pd.get_dummies(frontal["sex"], prefix="sex"),
        ],
        axis=1,
    )
    membership = classes.groupby(frontal["patient_id"]).max().sort_index()
    sizes = frontal.groupby("patient_id").size().loc[membership.index]
    splits = stratify_groups(membership.to_numpy(), sizes.to_numpy(), SPLIT_FRACTIONS, seed=SPLIT_SEED)
    out = pd.Series(splits, index=membership.index)
    others = df.loc[~df["patient_id"].isin(out.index), "patient_id"].drop_duplicates()
    return pd.concat([out, pd.Series(others.map(patient_split).to_numpy(), index=others.to_numpy())])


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
    df["split"] = df["patient_id"].map(stratified_patient_splits(df))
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
