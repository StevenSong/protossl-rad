import json
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from ...defines import canonical_view
from ._downstream_rules import ORDER_COLUMNS, ORDER_TAGS, check_scorable_labels, exposure_order, keep_first_images
from ._midrc_image_lists import CORRUPT_IMAGES, LATERAL_IMAGES
from ._splits import demographic_classes, demographic_train_subsets, stratified_group_splits

# MIDRC Open-A1_SCCM_VIRUS (data.midrc.org, from the ACR): hospital patients with a COVID-19 test in the SCCM VIRUS
# registry, labels = the comorbidities of its case form, abstracted from the chart, not read from images. unpacked from
# the portal's zips, without its CTs: <root>/images/<case>/<study uid>/<series uid>/<image uid>.dcm (CR and DX). the
# labels are the portal's case table, exported as JSON (Exploration > Cases). MANIFEST_FILE is its file manifest (md5 of
# every zip), not read here. read by the data manifest recipe only (protossl_rad.tools.build_data_manifest), runs read
# the manifest
CASES_FILE = "clinical/MIDRC_Cases_table.json"
MANIFEST_FILE = "clinical/MIDRC_case_manifest.json"
IMAGES_DIR = "images"
# the label set, MIDRC's own names, most frequent first: every condition that can be scored on the test cases
# (`_downstream_rules.check_scorable_labels`), except EXCLUDED_CONDITIONS
CONDITIONS = [
    "Hypertension",
    "Dyslipidemia/Hyperlipidemia",
    "Diabetes (DM)",
    "Obesity",
    "Chronic Kidney Disease",
    "Coronary Artery Disease",
    "Chronic Pulmonary Disease(Not Asthma)",
    "Congestive Heart Failure",
    "Asthma (Physician Diagnosed)",
    "Valvular Heart Disease",
    "OSA/ Home CPAP/Bi-Pap Use",
    "Depression",
    "History Of Solid Organ Or BoneMarrow Transplant",
    "Cardiac Arrhythmias",
]
# the test every case has one of, the registry's entry criterion rather than a comorbidity
EXCLUDED_CONDITIONS = ["COVID-19"]
# ViewPosition values of frontal images besides `canonical_view`'s
FRONTAL_VIEW_TAGS = ("CHEST AP PORT X-",)
# half the images have no ViewPosition. those are frontal unless the series or study description names another view or
# several (checked by eye on all of them)
NOT_SINGLE_FRONTAL = "LAT|2 V|2V|DECUB"
NOT_CHEST = ("ABDOMEN", "SKULL", "KNEE", "PORT C SPINE", "LOWER EXTREMITY")  # BodyPartExamined
# ImageType's first two values of dual-energy bone and soft-tissue images, made from an image that is kept
DERIVED_IMAGE_TYPE = ("DERIVED", "SECONDARY")
MIN_AGE = 18
# the age of the cases with none in the case table or the DICOMs: the table's ages stop at 89, and these cases'
# conditions are as the oldest cases', so their age is likely hidden for being over 89. it only picks their age bin
UNKNOWN_AGE = 90
# no official split: as PadChest (see `_padchest_dataset`), cases split 50 / 10 / 40 by ProtoSSL's PTB-XL stratifier on
# CONDITIONS, age bins and sex
SPLIT_FRACTIONS = {"train": 0.5, "val": 0.1, "test": 0.4}
SPLIT_SEED = 0
# ProtoSSL's nested training subsets (`_splits.nested_train_subsets`, a positive of each condition held out, age bin x
# sex) of the training images: powers of 2 from 256 below the full split (~2,250 images)
TRAIN_SUBSET_SIZES = (2048, 1024, 512, 256)
HEADER_TAGS = [
    "Modality",
    "PatientID",
    "PatientAge",
    "StudyInstanceUID",
    "SOPInstanceUID",
    "ViewPosition",
    "BodyPartExamined",
    "SeriesDescription",
    "StudyDescription",
    "ImageType",
    "SamplesPerPixel",
    "BitsAllocated",
    "Rows",
    "Columns",
    *ORDER_TAGS,
]


def _read_cases(path: str | Path) -> list[dict]:
    cases = json.loads(Path(path).read_text())
    if len({c["submitter_id"] for c in cases}) != len(cases):
        raise ValueError(f"{path} lists a case twice")
    return cases


def read_midrc_conditions(path: str) -> pd.DataFrame:
    """
    the cases' conditions, a data manifest label set reader (`_manifest_labels`). the portal stores only the conditions
    a case has (some more than once), no "no": a condition that isn't listed is taken as absent, also for the cases
    without any
    :param path: full path to CASES_FILE
    :returns: one row per case (patient_id index), a column per condition of the table: 1 listed / 0 not listed
    """
    cases = _read_cases(path)
    listed = [{c["condition_name"] for c in case["conditions"] or []} for case in cases]
    names = sorted(set().union(*listed))
    index = pd.Index([c["submitter_id"] for c in cases], name="patient_id")
    return pd.DataFrame([[float(n in has) for n in names] for has in listed], index=index, columns=names)


def _read_header(path: str) -> dict:
    import pydicom

    ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=HEADER_TAGS)
    header = {t: ds.get(t) for t in HEADER_TAGS}
    header["ImageType"] = tuple(header["ImageType"] or ())
    return {t: v if t == "ImageType" or v is None else str(v) for t, v in header.items()}


def _years(age: str | None) -> float:
    # a DICOM age string ("063Y", "007M") in whole years, NaN if blank
    if not age:
        return float("nan")
    if age[-1] not in "YMWD":
        raise ValueError(f"unexpected PatientAge {age!r}")
    return float(age[:-1]) if age[-1] == "Y" else float(int(age[:-1]) // 12) if age[-1] == "M" else 0.0


def read_midrc_images(dataset_path: str) -> pd.DataFrame:
    """
    :returns: one row per image on disk: image_id, patient_id (the case), study_id, view_raw (ViewPosition), view,
        rel_path, width, height, age (the case table's, else the DICOMs', else UNKNOWN_AGE), sex, ORDER_COLUMNS
        (when it was taken) and `excluded`, why a data manifest leaves the image out ("" = it doesn't)
    """
    root = Path(dataset_path)
    paths = sorted((root / IMAGES_DIR).glob("*/*/*/*.dcm"))
    with Pool(16) as pool:  # processes: parsing the headers is CPU bound
        headers = pool.imap(_read_header, map(str, paths), chunksize=64)
        raw = pd.DataFrame(list(tqdm(headers, total=len(paths), desc="Reading midrc-sccm-virus headers")))
    text = raw[["ViewPosition", "BodyPartExamined", "SeriesDescription", "StudyDescription"]].fillna("")
    df = pd.DataFrame(
        {
            "image_id": raw["SOPInstanceUID"],
            "patient_id": raw["PatientID"],
            "study_id": raw["StudyInstanceUID"],
            "view_raw": text["ViewPosition"],
            "rel_path": [str(p.relative_to(root)) for p in paths],
            "width": raw["Columns"].astype(int),
            "height": raw["Rows"].astype(int),
        }
    )
    if not df["image_id"].is_unique or not (df["image_id"] == [p.stem for p in paths]).all():
        raise ValueError(f"{root / IMAGES_DIR} has an image twice or under another name than its SOPInstanceUID")
    if not (df["patient_id"] == [p.parts[-4] for p in paths]).all():
        raise ValueError(f"{root / IMAGES_DIR} has an image under another case than its PatientID")
    description = (text["SeriesDescription"] + " " + text["StudyDescription"]).str.upper()
    untagged = (df["view_raw"] == "") & ~description.str.contains(NOT_SINGLE_FRONTAL)
    df["view"] = df["view_raw"].map(canonical_view)
    df.loc[df["view_raw"].isin(FRONTAL_VIEW_TAGS) | untagged, "view"] = "frontal"
    df.loc[df["image_id"].isin(LATERAL_IMAGES), "view"] = "lateral"

    cases = pd.DataFrame(_read_cases(root / CASES_FILE)).set_index("submitter_id")
    missing = set(df["patient_id"]) - set(cases.index)
    if missing:
        raise ValueError(f"{CASES_FILE} has no row for {len(missing)} cases with images")
    dicom_age = raw["PatientAge"].map(_years).groupby(df["patient_id"]).min()
    age = pd.to_numeric(cases["age_at_index"]).reindex(dicom_age.index).fillna(dicom_age).fillna(UNKNOWN_AGE)
    df["age"], df["sex"] = df["patient_id"].map(age), df["patient_id"].map(cases["sex"])

    df = df.join(exposure_order(raw))
    color = (raw["SamplesPerPixel"] != "1") | (raw["BitsAllocated"] != "16")
    reasons = {  # the first that applies
        "not CR or DX": ~raw["Modality"].isin(["CR", "DX"]),
        "screenshot (color or 8-bit)": color,
        "not a chest image": text["BodyPartExamined"].isin(NOT_CHEST),
        "corrupt pixels": df["image_id"].isin(CORRUPT_IMAGES),
        "dual-energy bone or soft-tissue image": raw["ImageType"].map(lambda t: t[:2] == DERIVED_IMAGE_TYPE),
        "not frontal": df["view"] != "frontal",
        f"under {MIN_AGE}": df["age"] < MIN_AGE,
    }
    df["excluded"] = ""
    for reason, applies in reasons.items():
        df.loc[applies & (df["excluded"] == ""), "excluded"] = reason
    return df


def derive_midrc_images(dataset_path: str, *, min_short_edge: int) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    the images of a MIDRC SCCM VIRUS data manifest: the adults' frontal chest images with a short edge >=
    min_short_edge (DICOM Rows / Columns), split by case (`SPLIT_FRACTIONS`), then the first of each case in val and
    test and of each study in train (`keep_first_images`), nested training subsets of those (`TRAIN_SUBSET_SIZES`),
    both stratified on CONDITIONS. checks that they are the ones that can be scored (`check_scorable_labels`)
    :returns: one row per image, the data manifest's DATA_COLUMNS, and the number of images left out by reason (before
        the first ones are kept)
    """
    images = read_midrc_images(dataset_path)
    small = images[["width", "height"]].min(axis=1) < min_short_edge
    images.loc[small & (images["excluded"] == ""), "excluded"] = f"short edge < {min_short_edge}"
    left_out = images.loc[images["excluded"] != "", "excluded"].value_counts().sort_index().to_dict()
    images = images[images["excluded"] == ""].reset_index(drop=True)
    labels = read_midrc_conditions(str(Path(dataset_path) / CASES_FILE))
    positives = (labels.loc[images["patient_id"], CONDITIONS] == 1).set_axis(images.index)
    classes = pd.concat([positives, demographic_classes(images["age"], images["sex"])], axis=1)
    splits = stratified_group_splits(classes, images["patient_id"], SPLIT_FRACTIONS, seed=SPLIT_SEED)
    images["split"] = images["patient_id"].map(splits)
    images = keep_first_images(images, ORDER_COLUMNS)
    check_scorable_labels(labels, images, key="patient_id", label_names=CONDITIONS, excluded=EXCLUDED_CONDITIONS)
    positives = (labels.loc[images["patient_id"], CONDITIONS] == 1).set_axis(images.index)
    images["train_subset"] = demographic_train_subsets(images, positives, TRAIN_SUBSET_SIZES)
    return images, {k: int(v) for k, v in left_out.items()}
