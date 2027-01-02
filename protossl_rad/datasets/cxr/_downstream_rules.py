from collections.abc import Collection, Sequence

import numpy as np
import pandas as pd

# the rules every downstream data manifest shares (protossl_rad.tools.build_data_manifest): which images of a patient
# are kept (`keep_first_images`) and which labels can be scored (`check_scorable_labels`)
#
# the labels: those whose test AUROC has a 95% CI within +-MAX_CI_HALF_WIDTH, whatever its true value
MAX_CI_HALF_WIDTH = 0.10
# DICOM tags `exposure_order` reads
ORDER_TAGS = ["StudyDate", "StudyTime", "AcquisitionDate", "AcquisitionTime", "ContentDate", "ContentTime"]
ORDER_COLUMNS = ["study_date", "acquired", "created"]


def exposure_order(headers: pd.DataFrame) -> pd.DataFrame:
    """
    when DICOM images were taken, for `keep_first_images`. a scanner can store an exposure twice, as the standard image
    and then as a line-enhanced one (Carestream, GE) that no tag marks: both have about the same acquisition time and
    the standard one is created first
    :param headers: a row per image, ORDER_TAGS as strings or None
    :returns: ORDER_COLUMNS, same index, strings that sort by time: the study date; the acquisition date and time, or
        the study's where there is no acquisition date (its time is then a 000000 placeholder); the content date and
        time
    """
    h = headers[ORDER_TAGS].fillna("")
    if (h[["StudyDate", "StudyTime"]] == "").any(axis=None):
        raise ValueError("an image has no study date or time")
    acquired = (h["AcquisitionDate"] + h["AcquisitionTime"]).where(
        (h["AcquisitionDate"] != "") & (h["AcquisitionTime"] != ""), h["StudyDate"] + h["StudyTime"]
    )
    order = [h["StudyDate"], acquired, h["ContentDate"] + h["ContentTime"]]
    return pd.concat(order, axis=1, keys=ORDER_COLUMNS)


def keep_first_images(images: pd.DataFrame, order: Sequence[str]) -> pd.DataFrame:
    """
    the first image of each patient in val and test (as ProtoSSL's ECG datasets), so each patient counts once, and the
    first image of each study in train. applied after the split, which then doesn't depend on it
    :param images: one row per image: image_id, patient_id, study_id, split and the columns of `order`
    :param order: the columns to sort by, earliest first, ties by image_id
    :returns: the kept rows in their original order, reindexed
    """
    if images[list(order)].isna().any(axis=None):
        raise ValueError(f"an image has no {' / '.join(order)}")
    ranked = images.sort_values([*order, "image_id"])
    train = ranked["split"] == "train"
    kept = [ranked[train].drop_duplicates("study_id"), ranked[~train].drop_duplicates("patient_id")]
    return images.loc[pd.concat(kept).index.sort_values()].reset_index(drop=True)


def auroc_ci_half_width(positives: int, negatives: int) -> float:
    # the half-width of an AUROC's 95% CI (Hanley and McNeil 1982, one image per patient) at the true AUROC that makes
    # it widest
    if min(positives, negatives) < 1:
        return float("inf")
    a = np.linspace(0, 1, 1001)
    q1, q2 = a / (2 - a), 2 * a**2 / (1 + a)
    variance = a * (1 - a) + (positives - 1) * (q1 - a**2) + (negatives - 1) * (q2 - a**2)
    return float(1.96 * np.sqrt(variance.max() / (positives * negatives)))


def check_scorable_labels(
    labels: pd.DataFrame,
    images: pd.DataFrame,
    *,  # enforce kwargs
    key: str,
    label_names: Collection[str],
    excluded: Collection[str] = (),
) -> None:
    """
    checks that a label set is every label of the source that can be scored (MAX_CI_HALF_WIDTH on the kept test images)
    but the `excluded` ones, and that each has a positive in every split. the label sets are written out in the code,
    this keeps them from being picked by hand
    :param labels: raw labels, a row per `key` value, a column per label of the source: 1 positive / 0 negative / blank
    :param images: the kept images, one row each: `key` and split
    """
    rows = labels.loc[images[key]].set_axis(images.index)
    test = rows[images["split"] == "test"]
    counts = pd.DataFrame({"positives": (test == 1).sum(), "negatives": (test == 0).sum()})
    widths = pd.Series([auroc_ci_half_width(*c) for c in counts.itertuples(index=False)], index=counts.index)
    scorable = set(widths.index[widths <= MAX_CI_HALF_WIDTH]) - set(excluded)
    if scorable != set(label_names):
        wrong = sorted(scorable ^ set(label_names))
        raise ValueError(f"the labels with a test AUROC CI within +-{MAX_CI_HALF_WIDTH} differ from the set: {wrong}")
    per_split = (rows[list(label_names)] == 1).groupby(images["split"]).sum()
    if not (per_split > 0).all(axis=None) or len(per_split) != 3:
        raise ValueError(f"a label has no positive in some split:\n{per_split}")
