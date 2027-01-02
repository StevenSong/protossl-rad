from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from ...defines import canonical_view
from ._downstream_rules import ORDER_COLUMNS, ORDER_TAGS, check_scorable_labels, exposure_order, keep_first_images
from ._splits import demographic_classes, demographic_train_subsets, stratified_group_splits

# COVID-19-NY-SBU (TCIA, Stony Brook University; CC BY 4.0), from the Imaging Data Commons v26: COVID-19 patients with
# the comorbidities of their chart, abstracted by hand, not read from images. CR and DX only:
# <root>/images/<patient>/<study uid>/<series uid>/<file>.dcm, 12-bit uncompressed DICOM. IDC names the files, their
# SOPInstanceUID is the image id. half of the images are a line-enhanced second copy of a standard one (Carestream), see
# `_downstream_rules.exposure_order`. read by the data manifest recipe only (protossl_rad.tools.build_data_manifest),
# runs read the manifest
CLINICAL_FILE = "clinical/covid_19_ny_sbu_clinical.parquet"
IMAGES_DIR = "images"
PATIENT_COLUMN = "dicom_patient_id"
# the table's comorbidities -> its column. each is Yes / No / NA (not known), heart failure by its type
COMORBIDITIES = {
    "Hypertension": "htn_v",
    "Diabetes": "dm_v",
    "Coronary artery disease": "cad_v",
    "Heart failure": "hf_ef_v",
    "Chronic kidney disease": "ckd_v",
    "Malignancy": "malignancies_v",
    "COPD": "copd_v",
    "Other lung disease": "other_lung_disease_v",
}
VALUES = {"Yes": 1.0, "HFpEF": 1.0, "HFrEF": 1.0, "No": 0.0, "NA": float("nan")}
# the label set: every comorbidity that can be scored on the test patients (`_downstream_rules.check_scorable_labels`).
# obesity isn't one of the table's abstracted comorbidities, only a flag of the measured BMI
LABELS = ["Hypertension", "Diabetes", "Coronary artery disease", "Other lung disease"]
NOT_CHEST = "ABDOMEN"  # in BodyPartExamined or StudyDescription
MIN_AGE = 18
# no official split: as PadChest (see `_padchest_dataset`), patients split 50 / 10 / 40 by ProtoSSL's PTB-XL stratifier
# on COMORBIDITIES, age bins and sex. on all eight, so the split doesn't depend on which can be scored
SPLIT_FRACTIONS = {"train": 0.5, "val": 0.1, "test": 0.4}
SPLIT_SEED = 0
# ProtoSSL's nested training subsets (`_splits.nested_train_subsets`, a positive of each label held out, age bin x sex)
# of the training images: powers of 2 from 256 below the full split
TRAIN_SUBSET_SIZES = (2048, 1024, 512, 256)
HEADER_TAGS = [
    "Modality",
    "PatientID",
    "PatientAge",
    "PatientSex",
    "StudyInstanceUID",
    "SOPInstanceUID",
    "ViewPosition",
    "BodyPartExamined",
    "StudyDescription",
    "Rows",
    "Columns",
    *ORDER_TAGS,
]


def read_nysbu_comorbidities(path: str) -> pd.DataFrame:
    """
    the patients' comorbidities, a data manifest label set reader (`_manifest_labels`)
    :param path: full path to CLINICAL_FILE
    :returns: one row per patient (patient_id index), a column per comorbidity of COMORBIDITIES: 1 yes / 0 no, blank =
        not known
    """
    raw = pd.read_parquet(path, columns=[PATIENT_COLUMN, *COMORBIDITIES.values()]).set_index(PATIENT_COLUMN)
    unexpected = set(raw.to_numpy().ravel()) - set(VALUES)
    if unexpected or not raw.index.is_unique:
        raise ValueError(f"{path} lists a patient twice or has values {sorted(map(str, unexpected))}")
    labels = raw.apply(lambda column: column.map(VALUES)).astype(float)
    return labels.set_axis(list(COMORBIDITIES), axis=1).rename_axis("patient_id")


def _read_header(path: str) -> dict:
    import pydicom

    ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=HEADER_TAGS)
    return {t: None if ds.get(t) is None else str(ds.get(t)) for t in HEADER_TAGS}


def read_nysbu_images(dataset_path: str) -> pd.DataFrame:
    """
    :returns: one row per image on disk: image_id, patient_id, study_id, view_raw (ViewPosition), view, rel_path, width,
        height, age (years), sex, ORDER_COLUMNS (when it was taken) and `excluded`, why a data manifest leaves the image
        out ("" = it doesn't)
    """
    root = Path(dataset_path)
    paths = sorted((root / IMAGES_DIR).glob("*/*/*/*.dcm"))
    with Pool(16) as pool:  # processes: parsing the headers is CPU bound
        headers = pool.imap(_read_header, map(str, paths), chunksize=64)
        raw = pd.DataFrame(list(tqdm(headers, total=len(paths), desc="Reading covid-19-ny-sbu headers")))
    if not (raw["PatientID"] == [p.parts[-4] for p in paths]).all() or not raw["SOPInstanceUID"].is_unique:
        raise ValueError(f"{root / IMAGES_DIR} has an image twice or under another patient than its PatientID")
    if not raw["PatientAge"].str.fullmatch(r"\d{3}Y").all():
        raise ValueError("an image has no PatientAge in years")
    df = pd.DataFrame(
        {
            "image_id": raw["SOPInstanceUID"],
            "patient_id": raw["PatientID"],
            "study_id": raw["StudyInstanceUID"],
            "view_raw": raw["ViewPosition"].fillna(""),
            "rel_path": [str(p.relative_to(root)) for p in paths],
            "width": raw["Columns"].astype(int),
            "height": raw["Rows"].astype(int),
            "age": raw["PatientAge"].str[:3].astype(int),
            "sex": raw["PatientSex"],
        }
    ).join(exposure_order(raw))
    df["view"] = df["view_raw"].map(canonical_view)
    comorbidities = read_nysbu_comorbidities(str(root / CLINICAL_FILE))
    missing = set(df["patient_id"]) - set(comorbidities.index)
    if missing:
        raise ValueError(f"{CLINICAL_FILE} has no row for {len(missing)} patients with images")
    answered = comorbidities.notna().all(axis=1)
    described = raw["BodyPartExamined"].fillna("") + " " + raw["StudyDescription"].fillna("")
    reasons = {  # the first that applies
        "not CR or DX": ~raw["Modality"].isin(["CR", "DX"]),
        "not a chest image": described.str.upper().str.contains(NOT_CHEST),
        "not frontal": df["view"] != "frontal",
        f"under {MIN_AGE}": df["age"] < MIN_AGE,
        "a comorbidity of the patient isn't known": ~df["patient_id"].map(answered).astype(bool),
    }
    df["excluded"] = ""
    for reason, applies in reasons.items():
        df.loc[applies & (df["excluded"] == ""), "excluded"] = reason
    return df


def derive_nysbu_images(dataset_path: str, *, min_short_edge: int) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    the images of a COVID-19-NY-SBU data manifest: the adults' frontal chest images with a short edge >= min_short_edge
    (DICOM Rows / Columns) of the patients whose COMORBIDITIES are all known, split by patient (`SPLIT_FRACTIONS`), then
    the first of each patient in val and test and of each study in train (`keep_first_images`), nested training subsets
    of those (`TRAIN_SUBSET_SIZES`). checks that LABELS are the comorbidities that can be scored
    (`check_scorable_labels`)
    :returns: one row per image, the data manifest's DATA_COLUMNS, and the number of images left out by reason (before
        the first ones are kept)
    """
    images = read_nysbu_images(dataset_path)
    small = images[["width", "height"]].min(axis=1) < min_short_edge
    images.loc[small & (images["excluded"] == ""), "excluded"] = f"short edge < {min_short_edge}"
    left_out = images.loc[images["excluded"] != "", "excluded"].value_counts().sort_index().to_dict()
    images = images[images["excluded"] == ""].reset_index(drop=True)
    labels = read_nysbu_comorbidities(str(Path(dataset_path) / CLINICAL_FILE))
    positives = (labels.loc[images["patient_id"]] == 1).set_axis(images.index)
    classes = pd.concat([positives, demographic_classes(images["age"], images["sex"])], axis=1)
    splits = stratified_group_splits(classes, images["patient_id"], SPLIT_FRACTIONS, seed=SPLIT_SEED)
    images["split"] = images["patient_id"].map(splits)
    images = keep_first_images(images, ORDER_COLUMNS)
    check_scorable_labels(labels, images, key="patient_id", label_names=LABELS)
    positives = (labels.loc[images["patient_id"], LABELS] == 1).set_axis(images.index)
    images["train_subset"] = demographic_train_subsets(images, positives, TRAIN_SUBSET_SIZES)
    return images, {k: int(v) for k, v in left_out.items()}
