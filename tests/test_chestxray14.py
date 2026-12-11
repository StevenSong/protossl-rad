import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from protossl_rad.datasets.cxr import DOWNSTREAM_DATASETS, PRETRAIN_DATASETS, ManifestCXRDataset, open_data_manifest
from protossl_rad.datasets.cxr import _chestxray14_dataset
from protossl_rad.datasets.cxr._chestxray14_dataset import (
    FOUR_FINDINGS_DIR,
    FOUR_FINDINGS_FILES,
    FOUR_FINDINGS_LABELS,
    GOOGLE_LABELS,
    METADATA_FILE,
    derive_google_four_findings_images,
    read_google_four_findings,
)
from protossl_rad.tools import build_data_manifest as tool

N_PATIENTS = 200
N_VAL_PATIENTS = 120  # Google's validation patients; the rest are its test patients


@pytest.fixture
def nih_root(tmp_path):
    # ChestX-ray14's Data_Entry table and images/<patient>_<follow-up>.png, 3 images per patient (the last one in no
    # Google set), and Google's release (the NIH columns + the 4 adjudicated labels, every label positive in ~20%)
    # beside it, linked into the root at GOOGLE_LABELS as on the host
    rng = np.random.default_rng(0)
    nih, google = tmp_path / "chestx-ray14", tmp_path / "nih-google-labels"
    (nih / "images").mkdir(parents=True)
    (google / Path(FOUR_FINDINGS_DIR).name).mkdir(parents=True)
    (nih / GOOGLE_LABELS).parent.mkdir()
    (nih / GOOGLE_LABELS).symlink_to("../../nih-google-labels")
    rows, labelled = [], {"val": [], "test": []}
    for p in range(1, N_PATIENTS + 1):
        sex, age = "MF"[p % 2], int(rng.integers(1, 90))
        for f in range(3):
            name = f"{p:08d}_{f:03d}.png"
            Image.fromarray(np.full((20, 24), p % 256, dtype=np.uint8)).save(nih / "images" / name)
            row = {
                "Image Index": name,
                "Finding Labels": "No Finding",
                "Follow-up #": f,
                "Patient ID": p,
                "Patient Age": age,
                "Patient Sex": sex,
                "View Position": "PA" if f % 2 else "AP",
                "OriginalImage[Width": 2500,
                "Height]": 2048,
            }
            rows.append(row)
            if f < 2:
                split = "val" if p <= N_VAL_PATIENTS else "test"
                labels = {label: rng.choice(["YES", "NO"], p=[0.2, 0.8]) for label in FOUR_FINDINGS_LABELS}
                gender = {"Patient Gender": row["Patient Sex"]}
                labelled[split].append({**{k: v for k, v in row.items() if k != "Patient Sex"}, **gender, **labels})
    pd.DataFrame(rows).to_csv(nih / METADATA_FILE, index=False)
    for split, rel in FOUR_FINDINGS_FILES.items():
        pd.DataFrame(labelled[split]).assign(**{"Set Id": split}).to_csv(nih / FOUR_FINDINGS_DIR / rel, index=False)
    assert any(google.rglob("*.csv"))  # written through the link
    return str(nih)


def test_chestxray14_is_downstream_only():
    assert "chestx-ray14" in DOWNSTREAM_DATASETS and "chestx-ray14" not in PRETRAIN_DATASETS


def test_read_google_four_findings(nih_root):
    labels = read_google_four_findings(f"{nih_root}/{FOUR_FINDINGS_DIR}")
    assert len(labels) == 2 * N_PATIENTS and list(labels.columns) == FOUR_FINDINGS_LABELS
    assert labels.index[0] == "00000001_000" and set(np.unique(labels.to_numpy())) == {0.0, 1.0}
    path = f"{nih_root}/{FOUR_FINDINGS_DIR}/{FOUR_FINDINGS_FILES['test']}"
    raw = pd.read_csv(path)
    raw.loc[0, "Fracture"] = "HEDGE"
    raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match="label values"):
        read_google_four_findings(f"{nih_root}/{FOUR_FINDINGS_DIR}")


@pytest.fixture(autouse=True)
def toy_subset_sizes(monkeypatch):
    # the toy train split has ~200 images
    monkeypatch.setattr(_chestxray14_dataset, "TRAIN_SUBSET_SIZES", (64, 32))


def test_derive_google_four_findings_images(nih_root):
    images = derive_google_four_findings_images(nih_root, views=("frontal",), min_short_edge=20)
    assert len(images) == 2 * N_PATIENTS and not images["image_id"].str.endswith("_002").any()
    assert images["study_id"].equals(images["image_id"]) and (images[["width", "height"]] == [24, 20]).all(axis=None)
    patient = images["patient_id"].astype(int)
    assert images.groupby("patient_id")["split"].nunique().max() == 1
    # Google's test set is the test split, its validation patients are split ~85 / 15
    assert (images["split"] == "test").equals(patient > N_VAL_PATIENTS)
    dev = images[patient <= N_VAL_PATIENTS].drop_duplicates("patient_id")["split"].value_counts(normalize=True)
    assert abs(dev["train"] - 0.85) < 0.05
    # nested subsets of the training images, every label positive in each
    labels = read_google_four_findings(f"{nih_root}/{FOUR_FINDINGS_DIR}").loc[images["image_id"]].set_axis(images.index)
    assert images.loc[images["split"] != "train", "train_subset"].isna().all()
    previous = set(images.index[images["split"] == "train"])
    for size in (64, 32):
        subset = set(images.index[(images["train_subset"] <= size).fillna(False).astype(bool)])
        assert len(subset) == size and subset <= previous and (labels.loc[list(subset)].sum() > 0).all()
        previous = subset


def test_google_four_findings_checks_its_release(nih_root):
    path = f"{nih_root}/{FOUR_FINDINGS_DIR}/{FOUR_FINDINGS_FILES['val']}"
    raw = pd.read_csv(path)
    raw.loc[0, "Patient ID"] = 999
    raw.to_csv(path, index=False)
    with pytest.raises(ValueError, match="patients or views differ"):
        derive_google_four_findings_images(nih_root, views=("frontal",), min_short_edge=20)


def args(out, recipe="google-four-findings"):
    return argparse.Namespace(out=str(out), recipe=recipe, report_labels=None, allow_dirty=True)


def test_google_four_findings_build_open_verify(nih_root, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tool, "PRETRAIN_MIN_SHORT_EDGE", 20)
    paths = {"chestx-ray14": nih_root}
    out = tmp_path / "data-manifests" / "google-four-findings-v1"
    tool.build(args(out), paths)
    assert sorted(p.name for p in out.iterdir()) == ["data.csv", "provenance.json"]  # nothing copied
    m = open_data_manifest(str(out))
    src = m.label_set("google-four-findings")["datasets"]["chestx-ray14"]
    assert m.role == "downstream" and src["root"] == "dataset" and src["path"] == FOUR_FINDINGS_DIR
    assert sorted(src["files"]) == sorted(f"{FOUR_FINDINGS_DIR}/{f}" for f in FOUR_FINDINGS_FILES.values())
    for split in ("train", "val", "test"):
        common = dict(manifest=m, name="chestx-ray14", dataset_path=nih_root, use_cache=False)
        ds = ManifestCXRDataset(**common, split=split, label_set="google-four-findings")
        assert ((ds.labels == 1).sum(0) > 0).all() and set(ds.labels.unique().tolist()) == {0, 1}
    tool.verify(argparse.Namespace(manifest=str(out)), paths)
    assert f"OK, {2 * N_PATIENTS} images reproduced" in capsys.readouterr().out
