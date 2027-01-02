import pandas as pd
import pytest

from protossl_rad.datasets.cxr._downstream_rules import (
    ORDER_TAGS,
    auroc_ci_half_width,
    check_scorable_labels,
    exposure_order,
    keep_first_images,
)


def headers(*rows):
    return pd.DataFrame(rows, columns=ORDER_TAGS)


def test_exposure_order():
    day = "19600101"
    h = headers(
        [day, "120000", day, "120500.5", day, "120502"],  # a standard image's line-enhanced copy, created later
        [day, "120000", day, "120500.5", day, "120501"],
        [day, "110000", None, "000000", None, "000000"],  # no acquisition date: the study's time, not the placeholder
        [day, "235900", "19600102", "000100", "19600102", "000101"],  # acquired after midnight
    )
    assert exposure_order(h).sort_values(["study_date", "acquired", "created"]).index.tolist() == [2, 1, 0, 3]
    with pytest.raises(ValueError, match="no study date"):
        exposure_order(headers([None, "120000", day, "1", day, "1"]))


def test_keep_first_images():
    rows = [
        ("a2", "A", "s1", "train", 1),
        ("a1", "A", "s1", "train", 1),  # the tie goes to the lower id
        ("a3", "A", "s2", "train", 2),
        ("b1", "B", "s3", "test", 5),
        ("b2", "B", "s4", "test", 3),
        ("c1", "C", "s5", "val", 1),
        ("c2", "C", "s5", "val", 0),
    ]
    images = pd.DataFrame(rows, columns=["image_id", "patient_id", "study_id", "split", "when"])
    kept = keep_first_images(images, ["when"])
    assert kept["image_id"].tolist() == ["a1", "a3", "b2", "c2"] and kept.index.tolist() == [0, 1, 2, 3]
    shuffled = keep_first_images(images.sample(frac=1, random_state=0), ["when"])
    assert set(shuffled["image_id"]) == set(kept["image_id"])
    with pytest.raises(ValueError, match="no when"):
        keep_first_images(images.assign(when=[None] + [1] * 6), ["when"])


def test_auroc_ci_half_width():
    # the fewest positives for +-.10 depend on the negatives
    for n, fewest in ((3000, 35), (922, 36), (432, 38)):
        assert auroc_ci_half_width(fewest, n - fewest) <= 0.10 < auroc_ci_half_width(fewest - 1, n - fewest + 1)
    assert auroc_ci_half_width(40, 400) == pytest.approx(auroc_ci_half_width(400, 40))
    assert auroc_ci_half_width(0, 10) == auroc_ci_half_width(10, 0) == float("inf")


def test_check_scorable_labels():
    ids = [f"p{i}" for i in range(300)]
    splits = ["test"] * 200 + ["val"] * 50 + ["train"] * 50
    images = pd.DataFrame({"patient_id": ids, "split": splits})
    labels = pd.DataFrame({"often": [1.0, 0.0] * 150, "all": 1.0, "rare": [1.0] + [0.0] * 299}, index=ids)
    labels["unknown"] = labels["often"].where(labels.index.isin(ids[:20]))  # known for too few
    check = dict(labels=labels, images=images, key="patient_id")
    check_scorable_labels(**check, label_names=["often"])
    with pytest.raises(ValueError, match="differ from the set: \\['rare'\\]"):
        check_scorable_labels(**check, label_names=["often", "rare"])
    with pytest.raises(ValueError, match="differ from the set: \\['often'\\]"):
        check_scorable_labels(**check, label_names=[])
    check_scorable_labels(**check, label_names=["often"], excluded=["all"])
    labels.loc[ids[200:250], "often"] = 0.0
    with pytest.raises(ValueError, match="no positive in some split"):
        check_scorable_labels(**check, label_names=["often"])
