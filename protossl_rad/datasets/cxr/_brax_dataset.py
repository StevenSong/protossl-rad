from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ...defines import VIEW_T, canonical_view
from .._utils import read_image_sizes
from ._report_labels import CHEXBERT_LABELS
from ._splits import age_bin, nested_train_subsets, stratify_groups

# BRAX (Brazilian labeled chest x-ray dataset, PhysioNet): one row per image, with the study's 14 CheXpert labels
# (CheXpert labeler on the reports: 1 / 0 / -1 uncertain / blank not mentioned), the DICOM ViewPosition, patient age
# (years, "85 or more") and sex. images at
#   <root>/images/id_<patient>/Study_<uid>/Series_<uid>/image-<uid>.png (8-bit, long edge 1024)
# ViewPosition is blank for ~27% of images, a mix of frontal and lateral, so they are "other" (not frontal)
METADATA_FILE = "master_spreadsheet_update.csv"
# BRAX has no official split. as ProtoSSL's ECG datasets without one (see `_splits`): patients split by its PTB-XL
# stratifier on the labels (positive = 1), age bins and sex of the images a data manifest keeps, so their prevalence
# is about the same in every split. a larger test split than ProtoSSL's 0.7 / 0.1 / 0.2 for the rare labels' test
# positives (Edema has 9 positive frontal images in all of BRAX). val and test keep all of a patient's kept images
# (ProtoSSL kept the first record per patient). read by the data manifest recipe only
# (protossl_rad.tools.build_data_manifest), runs read the manifest
SPLIT_FRACTIONS = {"train": 0.5, "val": 0.1, "test": 0.4}
SPLIT_SEED = 0
# ProtoSSL's nested training subsets (`nested_train_subsets`) of the kept training images: powers of 2 from 256
# below the full split (9,574 images)
TRAIN_SUBSET_SIZES = (8192, 4096, 2048, 1024, 512, 256)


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
