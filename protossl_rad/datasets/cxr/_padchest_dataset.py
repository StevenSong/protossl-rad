import ast
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ...defines import VIEW_T, canonical_view
from .._utils import read_image_sizes
from ._downstream_rules import check_scorable_labels, keep_first_images
from ._splits import demographic_classes, demographic_train_subsets, stratified_group_splits

# PadChest (Bustos et al., Med Image Anal 2020): one row per image in METADATA_FILE, images at <root>/images/<ImageID>
# (16-bit PNG, display-windowed over the full range). labels per image from its report's sentences (UMLS-based
# terms, a Python list literal per image), either by physicians ("MethodLabel" Physician) or by PadChest's RNN
# trained on those (RNN_model). only the physician-labelled images are used: no labeller-model noise, although
# still labels read from reports. "Projection" is the view (PA, AP, AP_horizontal = frontal). read by the data
# manifest recipe only (protossl_rad.tools.build_data_manifest), runs read the manifest
METADATA_FILE = "PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv.gz"
METHOD = "Physician"
# the labels the split stratifies on, PadChest's own names in this order: padchest-v2's label sets, so later manifests
# keep its splits
STRATIFY_LABELS = [
    "normal",
    "cardiomegaly",
    "interstitial pattern",
    "pleural effusion",
    "pneumonia",
    "apical pleural thickening",
    "infiltrates",
    "laminar atelectasis",
    "increased density",
    "callus rib fracture",
    "atelectasis",
    "nodule",
    "consolidation",
    "vascular hilar enlargement",
    "calcified granuloma",
    "vertebral anterior compression",
    "pacemaker",
    "NSG tube",
    "endotracheal tube",
    "central venous catheter via jugular vein",
    "COPD signs",
    "aortic elongation",
    "scoliosis",
    "vertebral degenerative changes",
    "air trapping",
    "aortic atheromatosis",
    "kyphosis",
    "hemidiaphragm elevation",
    "hiatal hernia",
    "bronchiectasis",
    "emphysema",
    "goiter",
]
# the label sets, PadChest's own names: together every term that can be scored on the test set
# (`_downstream_rules.check_scorable_labels`) but NOT_FINDINGS. overlap: the term maps to an intersection10 label
# (SupProto MCRN's labels, see `_chestxray14_dataset.CHEXBERT_FROM_NIH`): the mapping, by the CheXpert labeller's
# mention phrases or a synonym of one (calcified granuloma and granuloma: Lung Lesion already has nodule; alveolar pattern:
# airspace disease; heart insufficiency and hilar congestion: Edema's heart failure and vascular congestion);
# non-overlap: it doesn't. a literal phrase match isn't enough: pseudonodule ("nodule") and tuberculosis sequelae
# ("tube") are non-overlap, and so are the no_finding phrases (copd, emphysema, kyphosis, blunt, ...), which only clear
# No Finding
OVERLAP = {
    "cardiomegaly": "Cardiomegaly",
    "interstitial pattern": "Lung Opacity",
    "pleural effusion": "Pleural Effusion",
    "pneumonia": "Pneumonia",
    "apical pleural thickening": "Pleural Other",
    "infiltrates": "Lung Opacity",
    "laminar atelectasis": "Atelectasis",
    "increased density": "Lung Opacity",
    "atelectasis": "Atelectasis",
    "nodule": "Lung Lesion",
    "consolidation": "Consolidation",
    "calcified granuloma": "Lung Lesion",
    "alveolar pattern": "Lung Opacity",
    "hilar congestion": "Edema",
    "heart insufficiency": "Edema",
    "pulmonary mass": "Lung Lesion",
    "pleural thickening": "Pleural Other",
    "granuloma": "Lung Lesion",
}
# fractures and devices: Fracture and Support Devices aren't intersection10 labels, nor is Enlarged Cardiomediastinum
# (superior mediastinal enlargement). vascular hilar enlargement and vascular redistribution: no Edema phrase
NON_OVERLAP = [
    "COPD signs",
    "aortic elongation",
    "scoliosis",
    "vertebral degenerative changes",
    "air trapping",
    "aortic atheromatosis",
    "kyphosis",
    "hemidiaphragm elevation",
    "hiatal hernia",
    "bronchiectasis",
    "emphysema",
    "goiter",
    "callus rib fracture",
    "vertebral anterior compression",
    "vascular hilar enlargement",
    "pacemaker",
    "NSG tube",
    "endotracheal tube",
    "central venous catheter via jugular vein",
    "chronic changes",
    "costophrenic angle blunting",
    "fibrotic band",
    "volume loss",
    "pseudonodule",
    "sternotomy",
    "bronchovascular markings",
    "hilar enlargement",
    "suture material",
    "diaphragmatic eventration",
    "gynecomastia",
    "metal",
    "nipple shadow",
    "calcified densities",
    "aortic button enlargement",
    "dual chamber device",
    "flattened diaphragm",
    "mammary prosthesis",
    "osteosynthesis material",
    "supra aortic elongation",
    "single chamber device",
    "osteopenia",
    "tracheal shift",
    "descendent aortic elongation",
    "tuberculosis sequelae",
    "superior mediastinal enlargement",
    "mediastinic lipomatosis",
    "hyperinflated lung",
    "central venous catheter via subclavian vein",
    "hypoexpansion",
    "bullas",
    "vascular redistribution",
]
# terms about the study, not a finding in it
NOT_FINDINGS = ["normal", "unchanged", "suboptimal study"]
# no official split: as BRAX (see `_brax_dataset`), patients split 50 / 10 / 40 by ProtoSSL's PTB-XL stratifier on
# STRATIFY_LABELS, age bins and sex
SPLIT_FRACTIONS = {"train": 0.5, "val": 0.1, "test": 0.4}
SPLIT_SEED = 0
# ProtoSSL's nested training subsets (`_splits.nested_train_subsets`, a positive of each label of the label sets held
# out, age bin x sex) of the training images: powers of 2 from 256 below the full split (~13,000 images)
TRAIN_SUBSET_SIZES = (8192, 4096, 2048, 1024, 512, 256)


def _image_ids(image_id: pd.Series) -> pd.Series:
    return image_id.str.removesuffix(".png")


def read_padchest_labels(path: str) -> pd.DataFrame:
    """
    PadChest's labels, a data manifest label set reader (`_manifest_labels`): each image's list of label terms,
    stripped of surrounding whitespace (the table has e.g. " pleural effusion"), empty terms dropped
    :param path: full path to the release's METADATA_FILE
    :returns: one row per image (image_id index), a column per term: 1 listed / 0 not listed; blank for the images
        without a label list
    """
    raw = pd.read_csv(path, usecols=["ImageID", "Labels"], dtype=str)
    terms = raw["Labels"].map(lambda s: None if pd.isna(s) else sorted({t.strip() for t in ast.literal_eval(s)} - {""}))
    listed = terms.explode().dropna()
    labels = pd.crosstab(listed.index, listed.to_numpy()).clip(upper=1)
    labels = labels.reindex(range(len(raw)), fill_value=0).astype(float)
    labels[terms.isna().to_numpy()] = float("nan")
    return labels.set_axis(_image_ids(raw["ImageID"]).rename("image_id")).rename_axis(columns=None)


def read_padchest_images(dataset_path: str) -> pd.DataFrame:
    # one row per image of METADATA_FILE: image_id, patient_id, study_id, view_raw (Projection), view, rel_path, age
    # (years at the study: study year - birth year), sex, study_date (YYYYMMDD), method (MethodLabel)
    raw = pd.read_csv(Path(dataset_path) / METADATA_FILE, dtype=str, keep_default_na=False, na_values=[""])
    birth = pd.to_numeric(raw["PatientBirth"], errors="raise")
    df = pd.DataFrame(
        {
            "image_id": _image_ids(raw["ImageID"]),
            "patient_id": raw["PatientID"],
            "study_id": raw["StudyID"],
            "view_raw": raw["Projection"].fillna(""),
            "rel_path": "images/" + raw["ImageID"],
            "age": raw["StudyDate_DICOM"].str[:4].astype(int) - birth,
            "sex": raw["PatientSex_DICOM"],
            "study_date": raw["StudyDate_DICOM"],
            "method": raw["MethodLabel"],
        }
    )
    df["view"] = df["view_raw"].map(canonical_view)
    assert df["image_id"].is_unique
    return df


def derive_padchest_images(dataset_path: str, *, views: Sequence[VIEW_T], min_short_edge: int) -> pd.DataFrame:
    """
    the images of a PadChest data manifest: the physician-labelled images of the views with a short edge >=
    min_short_edge (PNG headers), split by patient (`SPLIT_FRACTIONS`, stratified on STRATIFY_LABELS), then the first
    of each patient in val and test and of each study in train (`keep_first_images`), nested training subsets of those
    (`TRAIN_SUBSET_SIZES`). checks the label sets (`check_scorable_labels`)
    :returns: one row per image, the data manifest's DATA_COLUMNS
    """
    images = read_padchest_images(dataset_path)
    images = images[(images["method"] == METHOD) & images["view"].isin(views)].reset_index(drop=True)
    images["width"], images["height"] = read_image_sizes(
        [str(Path(dataset_path) / p) for p in images["rel_path"]], desc="Reading padchest image sizes"
    )
    images = images[images[["width", "height"]].min(axis=1) >= min_short_edge].reset_index(drop=True)
    labels = read_padchest_labels(str(Path(dataset_path) / METADATA_FILE))
    positives = (labels.loc[images["image_id"], STRATIFY_LABELS] == 1).set_axis(images.index)
    classes = pd.concat([positives, demographic_classes(images["age"], images["sex"])], axis=1)
    splits = stratified_group_splits(classes, images["patient_id"], SPLIT_FRACTIONS, seed=SPLIT_SEED)
    images["split"] = images["patient_id"].map(splits)
    images = keep_first_images(images, ["study_date"])
    label_names = [*OVERLAP, *NON_OVERLAP]
    check_scorable_labels(labels, images, key="image_id", label_names=label_names, excluded=NOT_FINDINGS)
    positives = (labels.loc[images["image_id"], label_names] == 1).set_axis(images.index)
    images["train_subset"] = demographic_train_subsets(images, positives, TRAIN_SUBSET_SIZES)
    return images
