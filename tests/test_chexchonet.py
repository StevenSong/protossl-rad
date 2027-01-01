import argparse
import hashlib

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from protossl_rad.datasets.cxr import DOWNSTREAM_DATASETS, ManifestCXRDataset, open_data_manifest
from protossl_rad.datasets.cxr import _chexchonet_dataset
from protossl_rad.datasets.cxr._chexchonet_dataset import (
    BLANK_IMAGES,
    CHECKSUMS_FILE,
    LABELS,
    METADATA_FILE,
    SPLIT_FRACTIONS,
    derive_chexchonet_images,
    read_chexchonet_labels,
)
from protossl_rad.tools import build_data_manifest as tool

N_PATIENTS = 300


@pytest.fixture
def chexchonet_root(tmp_path, monkeypatch):
    # the release table, its checksum list and images/<patient>_<id>.jpg (224 x 224): 2 images per patient, whose
    # labels can differ, and a blank one
    rng = np.random.default_rng(0)
    (tmp_path / "images").mkdir()
    rows, checksums = [], []
    for p in range(N_PATIENTS):
        for i in range(2):
            name = f"patient{p}_{i}.jpg"
            pixels = rng.integers(0, 256, (224, 224), dtype=np.uint8)
            Image.fromarray(pixels).save(tmp_path / "images" / name)
            sha = hashlib.sha256((tmp_path / "images" / name).read_bytes()).hexdigest()
            checksums.append(f"{sha} images/{name}")
            slvh, dlv = int(rng.random() < 0.2), int(rng.random() < 0.1)
            rows.append(
                {
                    "patient_id": f"patient{p}",
                    "cxr_filename": name,
                    "age": 18 + p % 73,
                    "sex": "MF"[p % 2],
                    "slvh": slvh,
                    "dlv": dlv,
                    "composite_slvh_dlv": max(slvh, dlv),
                }
            )
    pd.DataFrame(rows).to_csv(tmp_path / METADATA_FILE, index=False)
    (tmp_path / CHECKSUMS_FILE).write_text("\n".join(checksums) + "\n")
    monkeypatch.setattr(_chexchonet_dataset, "BLANK_IMAGES", (checksums[5].split()[0],))  # patient2_1
    monkeypatch.setattr(_chexchonet_dataset, "TRAIN_SUBSET_SIZES", (128, 64))
    return str(tmp_path)


def test_chexchonet_constants():
    assert "chexchonet" in DOWNSTREAM_DATASETS
    assert len(set(BLANK_IMAGES)) == len(BLANK_IMAGES) == 15 and all(len(sha) == 64 for sha in BLANK_IMAGES)


def test_read_chexchonet_labels(chexchonet_root):
    labels = read_chexchonet_labels(f"{chexchonet_root}/{METADATA_FILE}")
    raw = pd.read_csv(f"{chexchonet_root}/{METADATA_FILE}")
    assert list(labels.columns) == ["SLVH", "DLV"] and labels.index[0] == "patient0_0"
    assert (labels.to_numpy() == raw[["slvh", "dlv"]].to_numpy()).all()


def test_derive_chexchonet_images(chexchonet_root, monkeypatch):
    images = derive_chexchonet_images(chexchonet_root)
    # every image but the blank one, at the released size
    assert len(images) == 2 * N_PATIENTS - 1 and "patient2_1" not in set(images["image_id"])
    assert (images[["width", "height"]] == 224).all(axis=None) and set(images["view"]) == {"frontal"}
    assert (images.groupby("patient_id")["split"].nunique() == 1).all()
    share = images.drop_duplicates("patient_id")["split"].value_counts(normalize=True)
    assert all(abs(share[split] - f) < 0.05 for split, f in SPLIT_FRACTIONS.items())
    labels = read_chexchonet_labels(f"{chexchonet_root}/{METADATA_FILE}").loc[images["image_id"]]
    labels = labels.set_axis(images.index)
    assert images.loc[images["split"] != "train", "train_subset"].isna().all()
    for size in (128, 64):
        subset = images.index[(images["train_subset"] <= size).fillna(False).astype(bool)]
        assert len(subset) == size and (labels.loc[subset].sum() > 0).all()
    # a blank image that isn't in the release fails the derivation
    monkeypatch.setattr(_chexchonet_dataset, "BLANK_IMAGES", ("0" * 64,))
    with pytest.raises(ValueError, match="0 of the 1 blank images"):
        derive_chexchonet_images(chexchonet_root)


def test_chexchonet_build_open_verify(chexchonet_root, tmp_path, capsys):
    out = tmp_path / "data-manifests" / "chexchonet-v1"
    paths = {"chexchonet": chexchonet_root}
    tool.build(argparse.Namespace(out=str(out), recipe="chexchonet", report_labels=None, allow_dirty=True), paths)
    m = open_data_manifest(str(out))
    assert sorted(m.label_sets) == ["chexchonet"] and m.label_set("chexchonet")["label_names"] == list(LABELS)
    for split in ("train", "val", "test"):
        common = dict(manifest=m, name="chexchonet", dataset_path=chexchonet_root, use_cache=False)
        ds = ManifestCXRDataset(**common, split=split, label_set="chexchonet")
        assert ((ds.labels == 1).sum(0) > 0).all() and set(ds.labels.unique().tolist()) == {0, 1}
    assert ds[0]["image"].size == (224, 224)
    tool.verify(argparse.Namespace(manifest=str(out)), paths)
    assert f"OK, {2 * N_PATIENTS - 1} images reproduced" in capsys.readouterr().out
