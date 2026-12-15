from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ...defines import VIEW_T, canonical_view
from .._utils import read_image_sizes
from ._splits import demographic_classes, demographic_train_subsets, stratified_group_splits

# NIH ChestX-ray14 (CXR8): one row per image in METADATA_FILE (patient id, age in years, sex, view), images at
# <root>/images/<patient>_<follow-up>.png (8-bit, 1024 x 1024). each image is its own visit, so study = image.
# two roles, each its own data manifest recipe: a pretraining source (every image, `derive_nih_pretrain_images`, its
# own text-mined labels pared to the CheXbert labels they cover, `read_nih_chexbert_labels`), and downstream (models
# pretrained without it), where its own 14 labels aren't used: the labels are Google's expert labels
# (Majkowska et al., Radiology 2019), a separate release of the adjudicated labels of 4 findings on a validation and
# a test set of ChestX-ray14 images, linked into the dataset root at GOOGLE_LABELS (not copied: the manifest records
# the files' sha256) (three radiologists, adjudicated until consensus). Google
# released no training labels: its test set is (part of) ChestX-ray14's official test list, its validation set is
# from the official train_val list, no patient in both. read by the data manifest recipes only
# (protossl_rad.tools.build_data_manifest), runs read the manifest
METADATA_FILE = "Data_Entry_2017_v2020.csv"
GOOGLE_LABELS = "derived/nih-google-labels"
FOUR_FINDINGS_DIR = f"{GOOGLE_LABELS}/four_findings_expert_labels"
# Google's split -> its adjudicated label file in FOUR_FINDINGS_DIR
FOUR_FINDINGS_FILES = {
    "val": "four_findings_expert_labels_validation_labels.csv",
    "test": "four_findings_expert_labels_test_labels.csv",
}
FOUR_FINDINGS_LABELS = ["Fracture", "Pneumothorax", "Airspace opacity", "Nodule or mass"]
# adjudicated values (the files' "HEDGE" is only in the individual readers' file)
FOUR_FINDINGS_CODES = {"YES": 1.0, "NO": 0.0}
# Google's test set is the test split as released (comparable to published results); Google's validation patients
# are split into train and val by ProtoSSL's stratifier (labels, age bins, sex). the view mix differs: Google's
# validation set is 88% AP, its test set 57%
TRAIN_VAL_FRACTIONS = {"train": 0.85, "val": 0.15}
SPLIT_SEED = 0
# ProtoSSL's nested training subsets (`_splits.nested_train_subsets`, age bin x sex) of the training images: powers
# of 2 from 256 below the full split (2,173 images)
TRAIN_SUBSET_SIZES = (2048, 1024, 512, 256)
# NIH's own labels: METADATA_FILE's Finding Labels, "|"-joined, text-mined from the reports
NIH_LABELS = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "No Finding",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
)
# the CheXbert labels NIH's labels cover (exact names, or the CheXpert labeller's mention phrases, the mapping of the
# VinDr / PadChest overlap label sets), in CHEXBERT_LABELS' order -> the NIH labels that make one positive. No Finding
# is left out: CheXbert's is cleared by any finding but Support Devices, NIH's by any of its 14
CHEXBERT_FROM_NIH = {
    "Cardiomegaly": ("Cardiomegaly",),
    "Lung Opacity": ("Infiltration",),
    "Lung Lesion": ("Mass", "Nodule"),
    "Edema": ("Edema",),
    "Consolidation": ("Consolidation",),
    "Pneumonia": ("Pneumonia",),
    "Atelectasis": ("Atelectasis",),
    "Pneumothorax": ("Pneumothorax",),
    "Pleural Effusion": ("Effusion",),
    "Pleural Other": ("Pleural_Thickening", "Fibrosis"),
}


def _image_ids(index: pd.Series) -> pd.Series:
    # <patient>_<follow-up>.png -> <patient>_<follow-up>
    return index.str.removesuffix(".png")


def _read_four_findings(path: Path) -> pd.DataFrame:
    # one of Google's adjudicated files: the NIH metadata columns plus the 4 labels (YES / NO)
    return pd.read_csv(path, dtype={"Image Index": str, "Patient ID": str})


def read_google_four_findings(path: str) -> pd.DataFrame:
    """
    Google's adjudicated four findings labels, a data manifest label set reader (`_manifest_labels`)
    :param path: full path to the dataset's FOUR_FINDINGS_DIR
    :returns: one row per image of its validation and test sets (image_id index), FOUR_FINDINGS_LABELS columns:
        1 present / 0 absent
    """
    frames = []
    for rel in FOUR_FINDINGS_FILES.values():
        raw = _read_four_findings(Path(path) / rel)
        values = raw[FOUR_FINDINGS_LABELS]
        unexpected = set(values.to_numpy().ravel()) - set(FOUR_FINDINGS_CODES)
        if unexpected:
            expected = list(FOUR_FINDINGS_CODES)
            raise ValueError(f"{rel} has label values {sorted(map(str, unexpected))}, expected {expected}")
        frames.append(values.replace(FOUR_FINDINGS_CODES).astype(float).set_axis(_image_ids(raw["Image Index"])))
    return pd.concat(frames).rename_axis("image_id")


def read_nih_images(dataset_path: str) -> pd.DataFrame:
    # one row per image of METADATA_FILE: image_id, patient_id (as in the file name), study_id (= image_id), view_raw,
    # view, rel_path, age (years), sex
    raw = pd.read_csv(Path(dataset_path) / METADATA_FILE, dtype={"Image Index": str})
    image_id = _image_ids(raw["Image Index"])
    patient = image_id.str.split("_").str[0]
    assert (patient.astype(int) == raw["Patient ID"]).all()
    df = pd.DataFrame(
        {
            "image_id": image_id,
            "patient_id": patient,
            "study_id": image_id,
            "view_raw": raw["View Position"],
            "rel_path": "images/" + raw["Image Index"],
            "age": raw["Patient Age"].astype(int),
            "sex": raw["Patient Sex"],
        }
    )
    df["view"] = df["view_raw"].map(canonical_view)
    assert df["image_id"].is_unique
    return df


def read_nih_chexbert_labels(path: str) -> pd.DataFrame:
    """
    NIH's own labels as the CheXbert labels they cover (`CHEXBERT_FROM_NIH`), a data manifest label set reader
    (`_manifest_labels`)
    :param path: full path to the dataset's METADATA_FILE
    :returns: one row per image (image_id index, = its study_id), CHEXBERT_FROM_NIH's columns: 1 when any of the
        label's NIH labels is listed, else 0
    """
    raw = pd.read_csv(path, dtype={"Image Index": str}, usecols=["Image Index", "Finding Labels"])
    listed = raw["Finding Labels"].str.split("|").explode()
    unexpected = set(listed) - set(NIH_LABELS)
    if unexpected:
        raise ValueError(f"{path} has Finding Labels {sorted(unexpected)}, expected {list(NIH_LABELS)}")
    labels = pd.DataFrame({c: listed.isin(nih).groupby(level=0).any() for c, nih in CHEXBERT_FROM_NIH.items()})
    return labels.astype(float).set_axis(_image_ids(raw["Image Index"])).rename_axis("image_id")


def derive_nih_pretrain_images(dataset_path: str, *, views: Sequence[VIEW_T], min_short_edge: int) -> pd.DataFrame:
    """
    the images of a pretraining data manifest: every image of the views with a short edge >= min_short_edge (PNG
    headers), all in train, the official test list included (as RAD-DINO pretrained on it), no training subsets
    :returns: one row per image, the data manifest's DATA_COLUMNS
    """
    images = read_nih_images(dataset_path)
    images = images[images["view"].isin(views)].reset_index(drop=True)
    images["width"], images["height"] = read_image_sizes(
        [str(Path(dataset_path) / p) for p in images["rel_path"]], desc="Reading chestx-ray14 image sizes"
    )
    images = images[images[["width", "height"]].min(axis=1) >= min_short_edge].reset_index(drop=True)
    return images.assign(split="train", train_subset=pd.NA)


def derive_google_four_findings_images(
    dataset_path: str, *, views: Sequence[VIEW_T], min_short_edge: int
) -> pd.DataFrame:
    """
    the images of a Google four findings data manifest: Google's labelled images of the views with a short edge >=
    min_short_edge (PNG headers). test = Google's test set, Google's validation patients split into train and val
    (`TRAIN_VAL_FRACTIONS`), nested training subsets (`TRAIN_SUBSET_SIZES`). every label has a positive in every
    split
    :returns: one row per image, the data manifest's DATA_COLUMNS
    """
    nih = read_nih_images(dataset_path).set_index("image_id", drop=False)
    google = {}
    for split, rel in FOUR_FINDINGS_FILES.items():
        raw = _read_four_findings(Path(dataset_path) / FOUR_FINDINGS_DIR / rel)
        ids = _image_ids(raw["Image Index"])
        missing = ~ids.isin(nih.index)
        if missing.any():
            examples = list(ids[missing][:5])
            raise ValueError(f"{int(missing.sum())} images of {rel} aren't in {METADATA_FILE}: {examples}")
        # Google's copy of the NIH metadata must agree with the release's
        rows = nih.loc[ids]
        if not ((rows["patient_id"].astype(int) == raw["Patient ID"].astype(int).to_numpy()).all()) or not (
            (rows["view_raw"] == raw["View Position"].to_numpy()).all()
        ):
            raise ValueError(f"{rel}'s patients or views differ from {METADATA_FILE}")
        google[split] = rows.assign(google_split=split)
    images = pd.concat(google.values()).reset_index(drop=True)
    if not images["image_id"].is_unique:
        raise ValueError("an image is in both of Google's sets")
    if images.groupby("patient_id")["google_split"].nunique().max() > 1:
        raise ValueError("a patient is in both of Google's sets")
    images = images[images["view"].isin(views)].reset_index(drop=True)
    images["width"], images["height"] = read_image_sizes(
        [str(Path(dataset_path) / p) for p in images["rel_path"]], desc="Reading chestx-ray14 image sizes"
    )
    images = images[images[["width", "height"]].min(axis=1) >= min_short_edge].reset_index(drop=True)
    labels = read_google_four_findings(str(Path(dataset_path) / FOUR_FINDINGS_DIR))
    positives = (labels.loc[images["image_id"]] == 1).set_axis(images.index)
    images["split"] = "test"
    dev = images[images["google_split"] == "val"]
    classes = pd.concat([positives.loc[dev.index], demographic_classes(dev["age"], dev["sex"])], axis=1)
    splits = stratified_group_splits(classes, dev["patient_id"], TRAIN_VAL_FRACTIONS, seed=SPLIT_SEED)
    images.loc[dev.index, "split"] = dev["patient_id"].map(splits)
    per_split = positives.groupby(images["split"]).sum()
    if not (per_split > 0).all(axis=None) or len(per_split) != 3:
        raise ValueError(f"a label has no positive in some split:\n{per_split}")
    images["train_subset"] = demographic_train_subsets(images, positives, TRAIN_SUBSET_SIZES)
    return images
