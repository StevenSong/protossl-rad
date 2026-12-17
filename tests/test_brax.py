import numpy as np
import pandas as pd
import pytest
from PIL import Image

from protossl_rad.datasets.cxr import CHEXBERT_LABELS, DOWNSTREAM_DATASETS, PRETRAIN_DATASETS
from protossl_rad.datasets.cxr import _brax_dataset
from protossl_rad.datasets.cxr._brax_dataset import (
    METADATA_FILE,
    SPLIT_FRACTIONS,
    derive_brax_images,
    read_brax_images,
    read_brax_labels,
    read_brax_study_labels,
)
from protossl_rad.datasets.cxr._splits import age_bin, nested_train_subsets, pool_rare_strata, stratify_groups

N_PATIENTS = 300
VIEWS = ["PA", "L", np.nan, "AP"]  # frontal, lateral, blank (other), frontal


@pytest.fixture
def brax_root(tmp_path):
    # the release's layout: master spreadsheet (unnamed index column) + images/<patient>/<study>/<series>/<image>.png.
    # one study per patient, 4 images, labels per study: every label positive for >= 10 patients, Cardiomegaly cycling
    # through 1 / 0 / uncertain / not mentioned
    rng = np.random.default_rng(0)
    rows = []
    for p in range(N_PATIENTS):
        patient = f"id_{p:04d}"
        labels = {label: rng.choice([1.0, 0.0, np.nan], p=[0.1, 0.3, 0.6]) for label in CHEXBERT_LABELS}
        labels["Cardiomegaly"] = [1.0, 0.0, -1.0, np.nan][p % 4]
        age = "85 or more" if p % 7 == 0 else str(rng.integers(0, 85))
        for i, view in enumerate(VIEWS):
            rel = f"images/{patient}/Study_{p}/Series_{i}/image-{p}-{i}.png"
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((20, 24), p % 256, dtype=np.uint8)).save(tmp_path / rel)
            rows.append(
                {
                    "DicomPath": rel.replace("images/", "Anonymized_DICOMs/").replace(".png", ".dcm"),
                    "PngPath": rel,
                    "PatientID": patient,
                    "PatientSex": "MF"[p % 2],
                    "PatientAge": age,
                    "AccessionNumber": 100 + p,
                    "ViewPosition": view,
                    **labels,
                }
            )
    pd.DataFrame(rows).to_csv(tmp_path / METADATA_FILE)
    return str(tmp_path)


def test_brax_roles():
    # downstream for models pretrained without it, a pretraining source of recipe pretrain-nih-brax
    assert "brax" in DOWNSTREAM_DATASETS and "brax" in PRETRAIN_DATASETS


def test_read_brax_study_labels(brax_root):
    path = f"{brax_root}/{METADATA_FILE}"
    labels = read_brax_study_labels(path)
    # one row per study (= patient here), the labels of each of its images
    assert labels.index.name == "study_id" and labels.index.is_unique and len(labels) == N_PATIENTS
    assert list(labels.columns) == CHEXBERT_LABELS
    images = read_brax_images(brax_root)
    per_image = read_brax_labels(path).loc[images["image_id"]].set_axis(images.index)
    pd.testing.assert_frame_equal(
        labels.loc[images["study_id"]].reset_index(drop=True), per_image.reset_index(drop=True), check_names=False
    )
    assert labels.loc["Study_0", "Cardiomegaly"] == 1 and np.isnan(labels.loc["Study_3", "Cardiomegaly"])
    # images of one study with different labels: not a study's labels
    raw = pd.read_csv(path, index_col=0)
    raw.loc[1, "Cardiomegaly"] = 0.0  # the second image of Study_0
    raw.to_csv(path)
    with pytest.raises(ValueError, match="1 studies have images with different labels"):
        read_brax_study_labels(path)


def test_read_brax_images(brax_root):
    images = read_brax_images(brax_root)
    assert len(images) == 4 * N_PATIENTS and images["image_id"].is_unique
    assert images.loc[images["patient_id"] == "id_0000", "age"].tolist() == [85] * 4  # "85 or more"
    # blank ViewPosition is "other", not frontal
    assert images.groupby("view").size().to_dict() == {"frontal": 600, "lateral": 300, "other": 300}
    assert images.loc[images["view"] == "other", "view_raw"].eq("").all()


def test_derive_brax_images(brax_root, monkeypatch):
    monkeypatch.setattr(_brax_dataset, "TRAIN_SUBSET_SIZES", (64, 32))
    images = derive_brax_images(brax_root, views=("frontal",), min_short_edge=20)
    assert len(images) == 2 * N_PATIENTS and set(images["view_raw"]) == {"PA", "AP"}
    assert (images[["width", "height"]].to_numpy() == [24, 20]).all()
    # patient-level split close to the fractions, every label positive in every split
    assert images.groupby("patient_id")["split"].nunique().max() == 1
    patients = images.drop_duplicates("patient_id")["split"].value_counts(normalize=True)
    assert all(abs(patients[split] - f) < 0.05 for split, f in SPLIT_FRACTIONS.items())
    positives = (read_brax_labels(f"{brax_root}/{METADATA_FILE}").loc[images["image_id"]] == 1).set_axis(images.index)
    assert (positives.groupby(images["split"]).sum() > 0).all(axis=None)
    # nested subsets of the training images: train_subset = the smallest one an image is in
    train = images[images["split"] == "train"]
    assert images.loc[images["split"] != "train", "train_subset"].isna().all()
    for size in (32, 64):
        subset = train[(train["train_subset"] <= size).fillna(False).astype(bool)]
        assert len(subset) == size and (positives.loc[subset.index].sum() > 0).all()
    with pytest.raises(ValueError, match="no positive"):  # every image below the size
        derive_brax_images(brax_root, views=("frontal",), min_short_edge=21)


def test_image_sizes_past_the_pil_pixel_limit(brax_root, monkeypatch):
    # sizes come from the headers, so an image above PIL's decompression bomb limit is measured (to be filtered), and
    # the limit is restored after
    from protossl_rad.datasets._utils import read_image_sizes

    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)  # the 24 x 20 images are > 2 x the limit
    rel = read_brax_images(brax_root)["rel_path"][:3]
    assert read_image_sizes([f"{brax_root}/{p}" for p in rel]) == ([24] * 3, [20] * 3)
    assert Image.MAX_IMAGE_PIXELS == 100


def test_age_bins_as_protossl():
    assert age_bin(pd.Series([0, 1, 20, 21, 80, 85])).tolist() == [-1, 0, 0, 1, 3, 4]


def test_stratify_groups():
    rng = np.random.default_rng(0)
    n = 3000
    membership = rng.random((n, 6)) < np.array([0.003, 0.01, 0.05, 0.2, 0.5, 1.0])
    sizes = rng.integers(1, 4, n)
    fractions = {"train": 0.5, "val": 0.1, "test": 0.4}
    split = stratify_groups(membership, sizes, fractions, seed=0)
    assert (split == stratify_groups(membership, sizes, fractions, seed=0)).all()
    for name, f in fractions.items():
        mask = split == name
        assert abs(sizes[mask].sum() / sizes.sum() - f) < 0.01
        # every class's groups split close to the fractions, the rarest (~9 groups) to the nearest group
        for k in range(membership.shape[1]):
            assert abs(membership[mask, k].sum() - f * membership[:, k].sum()) <= max(1, 0.01 * membership[:, k].sum())
    with pytest.raises(ValueError, match="sum to 1"):
        stratify_groups(membership, sizes, {"train": 0.5, "test": 0.4})
    with pytest.raises(ValueError, match="needs a class"):
        stratify_groups(np.zeros((3, 2), dtype=bool), np.ones(3), fractions)


def test_nested_train_subsets():
    rng = np.random.default_rng(0)
    n = 2000
    ids = pd.Index([f"img{i:05d}" for i in range(n)])
    labels = pd.DataFrame(rng.random((n, 4)) < [0.001, 0.01, 0.1, 0.5], index=ids, columns=list("abcd")).astype(int)
    labels.iloc[7, 0] = 1  # >= 1 positive per label
    strata = pd.Series(rng.choice(["x", "y", "z"], n, p=[0.6, 0.3, 0.1]), index=ids)
    subsets = nested_train_subsets(labels, strata, [1024, 256, 64])
    again = nested_train_subsets(labels, strata, [64, 256, 1024])  # deterministic, any order
    assert all(subsets[size].equals(again[size]) for size in subsets)
    previous = set(ids)
    for size in (1024, 256, 64):
        subset = subsets[size]
        assert len(subset) == size and set(subset) <= previous
        assert (labels.loc[subset].sum() > 0).all()
        shares = strata.loc[subset].value_counts(normalize=True)
        assert (abs(shares - strata.value_counts(normalize=True)) < 0.05).all()
        previous = set(subset)
    with pytest.raises(ValueError, match="no training positives"):
        nested_train_subsets(labels.assign(e=0), strata, [64])
    # a stratum of 1 row (or one that shrinks to 1) joins the largest; strata that never get that rare: unchanged
    lone = strata.copy()
    lone.iloc[[11, 12]] = ["w", "v"]
    rare = nested_train_subsets(labels, lone, [1024, 256, 64])
    assert all(len(rare[size]) == size for size in (1024, 256, 64))
    assert pool_rare_strata(strata).equals(strata) and pool_rare_strata(lone).iloc[[11, 12]].tolist() == ["x", "x"]
