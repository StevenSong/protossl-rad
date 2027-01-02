from multiprocessing.pool import ThreadPool
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from ._downstream_rules import check_scorable_labels, keep_first_images
from ._splits import stratified_group_splits, train_subset_column

# VinDr-CXR (PhysioNet): 18,000 adult postero-anterior CXRs as DICOM, <root>/{train,test}/<image_id>.dicom, with image
# labels by radiologists who read the images: in train each image by 3 of 17 radiologists independently (one row per
# reader), in test by the consensus of 5. the DICOMs keep no patient id, view or study tag (de-identification), so
# each image is its own patient and study; all are PA by the release's data filtering (Nguyen et al., Sci Data 2022)
# ("only valid PA-view CXRs of adults were retained"), a frontal view without a raw view tag. age and sex are missing
# for many images, so splits stratify on labels only. read by the data manifest recipe only
# (protossl_rad.tools.build_data_manifest), runs read the manifest
LABELS_DIR = "annotations"
# official split -> its image label file in LABELS_DIR
LABEL_FILES = {"train": "image_labels_train.csv", "test": "image_labels_test.csv"}
READERS_PER_TRAIN_IMAGE = 3
# a training image is positive for a label when at least this many of its readers marked it (the test set's labels
# are a consensus already)
MAJORITY = 2
# the labels the split and the training subsets stratify on (majority positives), VinDr's own names in this order:
# vindr-v2's label sets, so later manifests keep its splits and subsets
STRATIFY_LABELS = [
    "No finding",
    "Cardiomegaly",
    "Pneumonia",
    "ILD",
    "Pulmonary fibrosis",
    "Nodule/Mass",
    "Lung tumor",
    "Pleural thickening",
    "Pleural effusion",
    "Consolidation",
    "Atelectasis",
    "Lung Opacity",
    "Infiltration",
    "Pneumothorax",
    "Rib fracture",
    "Aortic enlargement",
    "Calcification",
    "Tuberculosis",
    "Mediastinal shift",
]
# the label sets, VinDr's own names. overlap: the label maps to an intersection10 label (SupProto MCRN's labels, see
# `_chestxray14_dataset.CHEXBERT_FROM_NIH`) by the CheXpert labeller's mention phrases, which CheXbert imitates: the
# mapping; non-overlap: it doesn't. together they are every label that can be scored on the test set
# (`_downstream_rules.check_scorable_labels`) but EXCLUDED_LABELS
OVERLAP = {
    "Cardiomegaly": "Cardiomegaly",
    "Pneumonia": "Pneumonia",
    "ILD": "Lung Opacity",
    "Pulmonary fibrosis": "Pleural Other",
    "Nodule/Mass": "Lung Lesion",
    "Lung tumor": "Lung Lesion",
    "Pleural thickening": "Pleural Other",
    "Pleural effusion": "Pleural Effusion",
    "Consolidation": "Consolidation",
    "Atelectasis": "Atelectasis",
    "Lung Opacity": "Lung Opacity",
    "Infiltration": "Lung Opacity",
}
# Aortic enlargement: Enlarged Cardiomediastinum's "contour" isn't an intersection10 label's
NON_OVERLAP = ["Aortic enlargement", "Calcification", "Tuberculosis"]
# not a finding, and the catch-alls
EXCLUDED_LABELS = ["No finding", "Other lesion", "Other disease"]
# the official test set is the test split, the official training images are split into train and val by ProtoSSL's
# stratifier on STRATIFY_LABELS
TRAIN_VAL_FRACTIONS = {"train": 0.9, "val": 0.1}
SPLIT_SEED = 0
# ProtoSSL's nested training subsets (`_splits.nested_train_subsets`, a positive of each STRATIFY_LABELS label held
# out) of the training images: powers of 2 from 256 below the full split (13,496 images). no age or sex (see above),
# so the rest is drawn without strata
TRAIN_SUBSET_SIZES = (8192, 4096, 2048, 1024, 512, 256)


def read_vindr_labels(path: str) -> pd.DataFrame:
    """
    VinDr's image labels, a data manifest label set reader (`_manifest_labels`): a training image is positive when
    >= MAJORITY of its READERS_PER_TRAIN_IMAGE readers marked the label, a test image is its consensus label
    :param path: full path to the release's LABELS_DIR
    :returns: one row per image (image_id index), a column per label of either file (train's "Other diseases" is test's
        "Other disease", each blank in the other split): 1 positive / 0 negative
    """
    train = pd.read_csv(Path(path) / LABEL_FILES["train"], dtype={"image_id": str, "rad_id": str})
    test = pd.read_csv(Path(path) / LABEL_FILES["test"], dtype={"image_id": str})
    for name, df in (("train", train), ("test", test)):
        values = df.drop(columns=["image_id", "rad_id"], errors="ignore")
        if not values.isin([0, 1]).all(axis=None):
            raise ValueError(f"{LABEL_FILES[name]} has label values other than 0 / 1")
    readers = train.groupby("image_id")["rad_id"].nunique()
    if (readers != READERS_PER_TRAIN_IMAGE).any() or train.duplicated(["image_id", "rad_id"]).any():
        raise ValueError(f"{LABEL_FILES['train']} doesn't have {READERS_PER_TRAIN_IMAGE} readers per image")
    votes = train.drop(columns="rad_id").groupby("image_id").sum()
    majority = (votes >= MAJORITY).astype(float)
    if not test["image_id"].is_unique or majority.index.isin(test["image_id"]).any():
        raise ValueError(f"{LABEL_FILES['test']} lists an image twice or a training image")
    return pd.concat([majority, test.set_index("image_id").astype(float)]).rename_axis("image_id")


def _dicom_size(path: str) -> tuple[int, int]:
    import pydicom

    ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=["Rows", "Columns"])
    return int(ds.Columns), int(ds.Rows)


def derive_vindr_images(dataset_path: str, *, min_short_edge: int) -> pd.DataFrame:
    """
    the images of a VinDr-CXR data manifest: every labelled image with a short edge >= min_short_edge (DICOM
    Rows / Columns), test = the official test set, the official training images split into train and val, nested
    training subsets (`TRAIN_SUBSET_SIZES`), both stratified on STRATIFY_LABELS. checks the label sets
    (`check_scorable_labels`)
    :returns: one row per image, the data manifest's DATA_COLUMNS
    """
    labels_dir = Path(dataset_path) / LABELS_DIR
    frames = []
    for split, rel in LABEL_FILES.items():
        ids = pd.read_csv(labels_dir / rel, dtype={"image_id": str}, usecols=["image_id"])["image_id"].unique()
        rel_paths = [f"{split}/{i}.dicom" for i in ids]
        frames.append(pd.DataFrame({"image_id": ids, "official": split, "rel_path": rel_paths}))
    images = pd.concat(frames, ignore_index=True)
    images["patient_id"] = images["study_id"] = images["image_id"]
    images["view_raw"], images["view"] = "", "frontal"
    with ThreadPool(64) as pool:
        paths = [str(Path(dataset_path) / p) for p in images["rel_path"]]
        sizes = list(tqdm(pool.imap(_dicom_size, paths, chunksize=64), total=len(paths), desc="Reading vindr sizes"))
    images["width"], images["height"] = zip(*sizes)
    images = images[images[["width", "height"]].min(axis=1) >= min_short_edge].reset_index(drop=True)
    labels = read_vindr_labels(str(labels_dir))
    positives = (labels.loc[images["image_id"], STRATIFY_LABELS] == 1).set_axis(images.index)
    images["split"] = "test"
    dev = images[images["official"] == "train"]
    splits = stratified_group_splits(positives.loc[dev.index], dev["image_id"], TRAIN_VAL_FRACTIONS, seed=SPLIT_SEED)
    images.loc[dev.index, "split"] = dev["image_id"].map(splits)
    # each image is its own patient and study: this keeps them all, and a repeated id would show in the counts
    images = keep_first_images(images, [])
    label_names = [*OVERLAP, *NON_OVERLAP]
    check_scorable_labels(labels, images, key="image_id", label_names=label_names, excluded=EXCLUDED_LABELS)
    train = images["split"] == "train"
    ids = images.loc[train, "image_id"]
    unstratified = pd.Series("all", index=ids)
    column = train_subset_column(positives[train].set_axis(ids), unstratified, TRAIN_SUBSET_SIZES)
    images["train_subset"] = column.reindex(images["image_id"]).to_numpy()
    return images
