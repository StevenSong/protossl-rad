from pathlib import Path

import pandas as pd

from .._utils import read_image_sizes
from ._downstream_rules import check_scorable_labels, keep_first_images
from ._splits import demographic_classes, demographic_train_subsets, stratified_group_splits

# CheXchoNet (Elias and Bhave, PhysioNet 2024): 71,589 PA CXRs of 24,689 patients with labels from echocardiograms
# within 12 months of the CXR, one row per image in METADATA_FILE, images at <root>/images/<cxr_filename>. the release
# ships them only as 224 x 224 px 8-bit jpeg (bicubic, then CLAHE), so no minimum image size applies. all are PA by the
# release's filtering, without a raw view tag, and there is no study id: each image is its own study. read by the data
# manifest recipe only (protossl_rad.tools.build_data_manifest), runs read the manifest
METADATA_FILE = "metadata.csv"
# the release's checksum of every file, which BLANK_IMAGES are found by
CHECKSUMS_FILE = "SHA256SUMS.txt"
# the release's binary labels: severe LV hypertrophy and dilated LV. composite_slvh_dlv is their union, redundant. the
# continuous measures behind them (ivsd, lvpwd, lvidd: each the max over the echos in the window) and the device and
# transplant flags aren't labels, analyses read them from METADATA_FILE
LABELS = {"SLVH": "slvh", "DLV": "dlv"}
# images without a film on them, only noise or black, found by eye among the images with the least large-scale
# structure: left out. by file sha256, as the release's file names hold its patient ids
BLANK_IMAGES = (
    "06b4bfabfd403a4d4dabf62506da938a582816ab8633e057708c71a388c47f72",
    "4a0598c1bd3e045bb7947fb8145612702f538ad8b52b53d4db55ef0b5a480504",
    "5e98f359cbcc949627ad7eacd12c3b6525290032d028508bc1978ef9f10d1458",
    "5fbfb6cc35adf5fe9d7ecc9db92eccc6400e50d552e98e1bbd9534864e0afa70",
    "60dc0fb6273f951f0439647805e858edc52806e1a864bdbd8377965efaaf9c4d",
    "6d43a5e042e6c059b6945bedf265f11a67510d63a6101517818afcabc0d3a49e",
    "7452616fe43f53eb02855b6a412da5502d8f078c4b0ec120d87cd98418430f4e",
    "7c2cb74bc732f377aae7ec9d058f23db8a9d05ab615b3acd26a7bed488599778",
    "88fc2cd54a3983af1234945a5e32f9e3b996ae7b9144196350b491427db92538",
    "8d896bf982e50066c115fd70a96b73ddec2a16f08f45f2d66b7249953e1833f9",
    "91f1efb2c0e39dbeedef91b0f61664e4068469f35898d702e4de1e5e12cb1749",
    "ad33903da110fe49e51b647c004f0edc0a64e6de3e24d2345df0e3dc873a7399",
    "b1efda25e993a17636be6d6776efd62240f7c07e719daad35af9b00b8048570e",
    "bad639412247c99e85174cac0ca89baf99f151da98d223d3633bf9b932f57f79",
    "bee0279c9464f5b32e1e398cb29e3ffefe9f7293175383de5e472482e9dc47cb",
)
# no official split: as PadChest (see `_padchest_dataset`), patients split 50 / 10 / 40 by ProtoSSL's PTB-XL stratifier
# on the labels, age bins and sex
SPLIT_FRACTIONS = {"train": 0.5, "val": 0.1, "test": 0.4}
SPLIT_SEED = 0
# ProtoSSL's nested training subsets (`_splits.nested_train_subsets`, a positive of each label held out, age bin x
# sex) of the training images: powers of 2 from 256 below the full split (~35,800 images)
TRAIN_SUBSET_SIZES = (32768, 16384, 8192, 4096, 2048, 1024, 512, 256)


def _image_ids(filename: pd.Series) -> pd.Series:
    return filename.str.removesuffix(".jpg")


def read_chexchonet_labels(path: str) -> pd.DataFrame:
    """
    CheXchoNet's echo labels, a data manifest label set reader (`_manifest_labels`)
    :param path: full path to the release's METADATA_FILE
    :returns: one row per image (image_id index), a column per label of LABELS: 1 positive / 0 negative
    """
    raw = pd.read_csv(path, usecols=["cxr_filename", *LABELS.values()], dtype={"cxr_filename": str})
    labels = raw[list(LABELS.values())].astype(float).set_axis(list(LABELS), axis=1)
    return labels.set_axis(_image_ids(raw["cxr_filename"]).rename("image_id"))


def read_chexchonet_images(dataset_path: str) -> pd.DataFrame:
    # one row per image of METADATA_FILE: image_id, patient_id, study_id, view_raw (none), view, rel_path, age, sex,
    # taken (cxr_time_offset, the time since a date of the release's), blank (one of BLANK_IMAGES)
    root = Path(dataset_path)
    raw = pd.read_csv(root / METADATA_FILE, dtype={"patient_id": str, "cxr_filename": str})
    lines = (root / CHECKSUMS_FILE).read_text().splitlines()
    checksums = {path: sha for sha, path in (line.split(maxsplit=1) for line in lines)}
    rel_path = "images/" + raw["cxr_filename"]
    image_id = _image_ids(raw["cxr_filename"])
    df = pd.DataFrame(
        {
            "image_id": image_id,
            "patient_id": raw["patient_id"],
            "study_id": image_id,
            "view_raw": "",
            "view": "frontal",
            "rel_path": rel_path,
            "age": raw["age"],
            "sex": raw["sex"],
            "taken": pd.to_timedelta(raw["cxr_time_offset"]),
            "blank": rel_path.map(checksums).isin(BLANK_IMAGES),
        }
    )
    if not df["image_id"].is_unique:
        raise ValueError(f"{METADATA_FILE} lists an image twice")
    return df


def derive_chexchonet_images(dataset_path: str) -> pd.DataFrame:
    """
    the images of a CheXchoNet data manifest: every image but BLANK_IMAGES, whatever its size, split by patient
    (`SPLIT_FRACTIONS`), then the first of each patient in val and test (`keep_first_images`; all in train, each image
    is its own study), nested training subsets of those (`TRAIN_SUBSET_SIZES`), both stratified on LABELS. checks that
    both can be scored (`check_scorable_labels`)
    :returns: one row per image, the data manifest's DATA_COLUMNS
    """
    images = read_chexchonet_images(dataset_path)
    if images["blank"].sum() != len(BLANK_IMAGES):
        raise ValueError(f"found {images['blank'].sum()} of the {len(BLANK_IMAGES)} blank images to leave out")
    images = images[~images["blank"]].reset_index(drop=True)
    images["width"], images["height"] = read_image_sizes(
        [str(Path(dataset_path) / p) for p in images["rel_path"]], desc="Reading chexchonet image sizes"
    )
    labels = read_chexchonet_labels(str(Path(dataset_path) / METADATA_FILE))
    positives = (labels.loc[images["image_id"]] == 1).set_axis(images.index)
    classes = pd.concat([positives, demographic_classes(images["age"], images["sex"])], axis=1)
    splits = stratified_group_splits(classes, images["patient_id"], SPLIT_FRACTIONS, seed=SPLIT_SEED)
    images["split"] = images["patient_id"].map(splits)
    images = keep_first_images(images, ["taken"])
    check_scorable_labels(labels, images, key="image_id", label_names=LABELS)
    positives = (labels.loc[images["image_id"]] == 1).set_axis(images.index)
    images["train_subset"] = demographic_train_subsets(images, positives, TRAIN_SUBSET_SIZES)
    return images
