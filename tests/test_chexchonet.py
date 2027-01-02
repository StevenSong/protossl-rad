import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from protossl_rad.datasets.cxr import DOWNSTREAM_DATASETS, ManifestCXRDataset, open_data_manifest
from protossl_rad.datasets.cxr import _chexchonet_dataset, _downstream_rules
from protossl_rad.datasets.cxr._chexchonet_dataset import (
    BLANK_IMAGES,
    CHECKSUMS_FILE,
    LABELS,
    METADATA_FILE,
    SPLIT_FRACTIONS,
    derive_chexchonet_images,
    read_chexchonet_labels,
)
from protossl_rad.tools import age_sex_baseline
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
                    # the second image was taken first
                    "cxr_time_offset": f"{2000 + p - 300 * i} days 09:20:05.326807",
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
    monkeypatch.setattr(_downstream_rules, "MAX_CI_HALF_WIDTH", 0.25)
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
    # no blank image, at the released size; every image in train, each patient's first elsewhere
    train = images["split"] == "train"
    assert "patient2_1" not in set(images["image_id"]) and images["patient_id"].nunique() == N_PATIENTS
    per_patient = images[train].groupby("patient_id").size()
    assert set(per_patient) <= {1, 2} and (per_patient == 1).sum() == ("patient2" in per_patient.index)
    first = images.loc[~train, "patient_id"] + "_1"
    assert (images.loc[~train, "image_id"] == first.replace("patient2_1", "patient2_0")).all()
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
    assert f"OK, {len(m.table)} images reproduced" in capsys.readouterr().out


def test_age_sex_features():
    age, sex = pd.Series([60, 80.0]), pd.Series(["Male", "F"])
    assert age_sex_baseline.age_sex_features(age, sex).tolist() == [[0, 0, 1, 0, 0], [2, 4, 0, 0, 0]]
    assert age_sex_baseline.age_sex_features(age[:1], pd.Series(["O"])).tolist() == [[0, 0, 0.5, 0, 0]]
    with pytest.raises(ValueError, match="1 images have no age"):
        age_sex_baseline.age_sex_features(pd.Series([60, None]), sex)
    with pytest.raises(ValueError, match="expected male, female or other"):
        age_sex_baseline.age_sex_features(age, pd.Series(["M", None]))


def test_age_sex_baseline(chexchonet_root, tmp_path, capsys):
    # SLVH is every patient over 60's, whatever the sex: age tells it, and not DLV, which stays random
    metadata = f"{chexchonet_root}/{METADATA_FILE}"
    raw = pd.read_csv(metadata)
    raw.assign(slvh=(raw["age"] > 60).astype(int)).to_csv(metadata, index=False)
    manifest, out = str(tmp_path / "m"), tmp_path / "runs" / "val"
    build = argparse.Namespace(out=manifest, recipe="chexchonet", report_labels=None, allow_dirty=True)
    tool.build(build, {"chexchonet": chexchonet_root})
    args = ["--data-manifest", manifest, "--labels", "chexchonet", "--dataset", "chexchonet", chexchonet_root]
    args += ["--part", "val", "--n-boot", "10", "--output-path", str(out)]
    age_sex_baseline.main(args)
    report = json.loads((out / "report.json").read_text())
    val = report["parts"]["val"]
    assert val["auroc"]["SLVH"] > 0.98 and val["auroc"]["DLV"] < 0.9
    # the images, labels and patients of the manifest's val split, in the order a bank's probe has them
    ds = ManifestCXRDataset(
        manifest=open_data_manifest(manifest),
        name="chexchonet",
        dataset_path=chexchonet_root,
        split="val",
        label_set="chexchonet",
        use_cache=False,
    )
    probs = torch.load(out / "probs.pt", weights_only=True)["val"]
    assert probs["image_keys"] == [f"chexchonet/{i}" for i in ds._df["image_id"]]
    assert torch.equal(probs["labels"], ds.labels) and torch.equal(probs["source_ids"], ds.source_ids)
    with pytest.raises(FileExistsError):
        age_sex_baseline.main(args)
