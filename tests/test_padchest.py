import argparse

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from protossl_rad.datasets.cxr import DOWNSTREAM_DATASETS, ManifestCXRDataset, open_data_manifest
from protossl_rad.datasets.cxr import _downstream_rules, _padchest_dataset
from protossl_rad.datasets.cxr._padchest_dataset import (
    METADATA_FILE,
    NON_OVERLAP,
    OVERLAP,
    SPLIT_FRACTIONS,
    derive_padchest_images,
    read_padchest_labels,
)
from protossl_rad.tools import build_data_manifest as tool

N_PATIENTS = 300
TERMS = [*OVERLAP, *NON_OVERLAP, "normal"]


@pytest.fixture
def padchest_root(tmp_path):
    # the release table (gzipped csv, label lists as Python literals) and images/<ImageID>: per patient a
    # physician-labelled PA, a physician-labelled lateral and an RNN-labelled AP (the last without a label list for
    # every 10th patient); every term in ~20% of the lists, some with a leading space as in the release
    rng = np.random.default_rng(0)
    (tmp_path / "images").mkdir()
    rows = []
    for p in range(N_PATIENTS):
        for i, (projection, method) in enumerate((("PA", "Physician"), ("L", "Physician"), ("AP", "RNN_model"))):
            image_id = f"img_{p}_{i}.png"
            Image.fromarray(np.full((20, 24), p * 100, dtype=np.uint16)).save(tmp_path / "images" / image_id)
            terms = [(" " if rng.random() < 0.3 else "") + t for t in TERMS if rng.random() < 0.2]
            labels = None if (i == 2 and p % 10 == 0) else str(terms + [""] * (p % 2))
            rows.append(
                {
                    "ImageID": image_id,
                    "StudyDate_DICOM": "20150914",
                    "StudyID": f"study_{p}",
                    "PatientID": f"patient_{p}",
                    "PatientBirth": str(1930 + p % 80),
                    "PatientSex_DICOM": "MF"[p % 2],
                    "Projection": projection,
                    "MethodLabel": method,
                    "Labels": labels,
                }
            )
    pd.DataFrame(rows).to_csv(tmp_path / METADATA_FILE, index=False)
    return str(tmp_path)


@pytest.fixture(autouse=True)
def toy_subset_sizes(monkeypatch):
    # the toy train split has ~150 images, up to 69 of them held out (one positive per label)
    monkeypatch.setattr(_padchest_dataset, "TRAIN_SUBSET_SIZES", (110, 90))
    monkeypatch.setattr(_downstream_rules, "MAX_CI_HALF_WIDTH", 0.3)


def test_padchest_is_downstream_only():
    assert "padchest" in DOWNSTREAM_DATASETS


def test_read_padchest_labels(padchest_root):
    labels = read_padchest_labels(f"{padchest_root}/{METADATA_FILE}")
    assert len(labels) == 3 * N_PATIENTS and set(labels.columns) == set(TERMS)  # stripped, empty terms dropped
    blank = [f"img_{p}_2" for p in range(0, N_PATIENTS, 10)]
    assert labels.loc[blank].isna().all(axis=None) and labels.drop(index=blank).notna().all(axis=None)
    raw = pd.read_csv(f"{padchest_root}/{METADATA_FILE}").set_index("ImageID").loc["img_1_0.png", "Labels"]
    listed = {t.strip() for t in eval(raw)} - {""}
    assert set(labels.columns[labels.loc["img_1_0"] == 1]) == listed


def test_derive_padchest_images(padchest_root):
    images = derive_padchest_images(padchest_root, views=("frontal",), min_short_edge=20)
    # only the physician-labelled frontal images
    assert len(images) == N_PATIENTS and images["image_id"].str.endswith("_0").all()
    assert images.loc[images["patient_id"] == "patient_5", "age"].item() == 2015 - 1935
    patients = images["split"].value_counts(normalize=True)
    assert all(abs(patients[split] - f) < 0.05 for split, f in SPLIT_FRACTIONS.items())
    # nested subsets of the training images, every split class positive in each
    labels = read_padchest_labels(f"{padchest_root}/{METADATA_FILE}").loc[images["image_id"], TERMS[:-1]]
    labels = labels.set_axis(images.index)
    assert images.loc[images["split"] != "train", "train_subset"].isna().all()
    previous = set(images.index[images["split"] == "train"])
    for size in (110, 90):
        subset = set(images.index[(images["train_subset"] <= size).fillna(False).astype(bool)])
        assert len(subset) == size and subset <= previous and (labels.loc[list(subset)].sum() > 0).all()
        previous = subset


def test_padchest_build_open_verify(padchest_root, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tool, "PRETRAIN_MIN_SHORT_EDGE", 20)
    out = tmp_path / "data-manifests" / "padchest-v1"
    paths = {"padchest": padchest_root}
    tool.build(argparse.Namespace(out=str(out), recipe="padchest", report_labels=None, allow_dirty=True), paths)
    m = open_data_manifest(str(out))
    assert m.label_set("padchest-overlap")["label_names"] == list(OVERLAP) and "normal" not in OVERLAP
    assert m.label_set("padchest-non-overlap")["label_names"] == NON_OVERLAP
    assert m.label_set("padchest")["label_names"] == [*OVERLAP, *NON_OVERLAP]
    for split in ("train", "val", "test"):
        for label_set in m.label_sets:
            common = dict(manifest=m, name="padchest", dataset_path=padchest_root, use_cache=False)
            ds = ManifestCXRDataset(**common, split=split, label_set=label_set)
            assert ((ds.labels == 1).sum(0) > 0).all() and set(ds.labels.unique().tolist()) == {0, 1}
    tool.verify(argparse.Namespace(manifest=str(out)), paths)
    assert f"OK, {N_PATIENTS} images reproduced" in capsys.readouterr().out
