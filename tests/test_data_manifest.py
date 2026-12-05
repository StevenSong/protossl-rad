import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from protossl_rad.datasets.cxr import DATA_COLUMNS, ManifestCXRDataset, make_manifest_dataset, open_data_manifest
from protossl_rad.datasets.cxr import _data_manifest
from protossl_rad.datasets.cxr._data_manifest import (
    DATA_FILE,
    DATA_MANIFEST_FORMAT,
    PROVENANCE_FILE,
    data_table_bytes,
    file_sha256,
    image_set_sha256,
    read_data_table,
)
from protossl_rad.defines import UNKNOWN_LABEL

LABELS = ["Cardiomegaly", "Edema"]


def image_rows(dataset: str, rows: list[tuple]) -> list[dict]:
    # rows: (image_id, patient, split, train_subset, Cardiomegaly, Edema)
    return [
        {
            "dataset": dataset,
            "image_id": image_id,
            "patient_id": patient,
            "study_id": f"{patient}_s1",
            "split": split,
            "view_raw": "PA",
            "view": "frontal",
            "rel_path": f"img/{image_id}.png",
            "width": 30 + i,
            "height": 40,
            "train_subset": subset,
            "Cardiomegaly": cm,
            "Edema": ed,
        }
        for i, (image_id, patient, split, subset, cm, ed) in enumerate(rows)
    ]


MIMIC = image_rows(
    "mimic-cxr",
    [
        # unsorted on purpose: the canonical table is sorted by dataset and image_id
        ("m3", "p2", "val", None, 0, 1),
        ("m1", "p1", "train", 2, 1, 0),
        ("m2", "p1", "train", 4, 0, UNKNOWN_LABEL),
        ("m4", "p3", "train", None, 1, 1),
        ("m5", "p0", "test", None, 0, 0),
        ("m6", "p4", "train", 2, 0, 0),
        ("m7", "p4", "train", 4, 1, 0),
    ],
)
REX = image_rows("rexgradient", [("r1", "q1", "train", None, 0, 0), ("r2", "q2", "test", None, 1, 1)])


def write_manifest(root: Path, rows: list[dict], *, role="pretrain", label_names=LABELS, provenance=None) -> str:
    # a data manifest directory as the builder publishes it, returns the data.csv sha256
    root.mkdir(parents=True)
    table = pd.DataFrame(rows)
    (root / DATA_FILE).write_bytes(data_table_bytes(table, label_names))
    sha = file_sha256(root / DATA_FILE)
    out = {
        "format": DATA_MANIFEST_FORMAT,
        "role": role,
        "label_names": label_names,
        "datasets": {name: {} for name in sorted(set(table["dataset"]))},
        "image_set_sha256": image_set_sha256(table),
        "files": {DATA_FILE: sha},
        **(provenance or {}),
    }
    (root / PROVENANCE_FILE).write_text(json.dumps(out))
    return sha


def write_images(root: Path, rows: list[dict]):
    for r in rows:
        path = root / r["rel_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((r["height"], r["width"]), 7, dtype=np.uint8)).save(path)


@pytest.fixture
def manifest(tmp_path):
    sha = write_manifest(tmp_path / "manifest", MIMIC + REX)
    roots = {"mimic-cxr": tmp_path / "mimic", "rexgradient": tmp_path / "rex"}
    write_images(roots["mimic-cxr"], MIMIC)
    write_images(roots["rexgradient"], REX)
    return open_data_manifest(str(tmp_path / "manifest"), sha), {k: str(v) for k, v in roots.items()}


def test_data_table_canonical_and_round_trip(tmp_path):
    data = data_table_bytes(pd.DataFrame(MIMIC + REX), LABELS)
    # the same rows in another order and with other dtypes give the same bytes
    shuffled = pd.DataFrame(list(reversed(MIMIC + REX))).astype({"width": float, "Edema": float})
    assert data_table_bytes(shuffled, LABELS) == data
    lines = data.decode().splitlines()
    assert lines[0] == ",".join(DATA_COLUMNS + LABELS)
    assert lines[1] == "mimic-cxr,m1,p1,p1_s1,train,PA,frontal,img/m1.png,31,40,2,1,0"
    assert lines[4] == "mimic-cxr,m4,p3,p3_s1,train,PA,frontal,img/m4.png,33,40,,1,1"  # no subset: blank
    (tmp_path / "data.csv").write_bytes(data)
    table = read_data_table(tmp_path / "data.csv", LABELS)
    assert str(table["train_subset"].dtype) == "Int64" and table["Edema"].dtype.kind == "i"
    assert data_table_bytes(table, LABELS) == data


def test_image_set_sha256_is_the_label_set_images_csv():
    # the identity of a manifest's images = sha256 of the 4-column images.csv label sets (mcr-v1) wrote
    expected = "dataset,image_id,study_id,split\nmimic-cxr,m1,p1_s1,train\nrexgradient,r2,q2_s1,test\n"
    rows = [MIMIC[1], REX[1]]
    assert image_set_sha256(pd.DataFrame(rows[::-1])) == hashlib.sha256(expected.encode()).hexdigest()


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda r: r[0].update(split="tune"), "split values"),
        (lambda r: r[0].update(view="sideways"), "view values"),
        (lambda r: r[0].update(Edema=2), "label Edema has values"),
        (lambda r: r[0].update(train_subset=2), "train_subset outside the train split"),
        (lambda r: r[1].update(train_subset=0), "non-positive train_subset"),
        (lambda r: r[0].update(width=0), "non-positive image sizes"),
        (lambda r: r[0].update(rel_path=""), "blank rel_path"),
        (lambda r: r.append(dict(r[0])), "lists an image twice"),
    ],
)
def test_data_table_rejects(change, match):
    rows = [dict(r) for r in MIMIC]
    change(rows)
    with pytest.raises(ValueError, match=match):
        data_table_bytes(pd.DataFrame(rows), LABELS)


def test_read_data_table_rejects_unsorted_and_columns(tmp_path):
    lines = data_table_bytes(pd.DataFrame(MIMIC), LABELS).decode().splitlines(keepends=True)
    (tmp_path / "unsorted.csv").write_text(lines[0] + lines[2] + lines[1] + "".join(lines[3:]))
    with pytest.raises(ValueError, match="isn't sorted"):
        read_data_table(tmp_path / "unsorted.csv", LABELS)
    (tmp_path / "ok.csv").write_text("".join(lines))
    with pytest.raises(ValueError, match="expected"):
        read_data_table(tmp_path / "ok.csv", LABELS[::-1])


def test_open_data_manifest(manifest, tmp_path):
    m, _ = manifest
    assert m.role == "pretrain" and m.label_names == LABELS and m.datasets == ["mimic-cxr", "rexgradient"]
    assert m.train_subset_sizes == [2, 4]
    with pytest.raises(ValueError, match="expected"):
        open_data_manifest(m.root, "0" * 64)
    with pytest.raises(ValueError, match="opened by its data.csv sha256"):
        open_data_manifest(m.root, None)


def test_open_data_manifest_checks_provenance(tmp_path):
    root = tmp_path / "m"
    sha = write_manifest(root, MIMIC)
    provenance = json.loads((root / PROVENANCE_FILE).read_text())

    def opened_with(**changes):
        (root / PROVENANCE_FILE).write_text(json.dumps({**provenance, **changes}))
        return open_data_manifest(str(root), sha)

    with pytest.raises(ValueError, match="is not a"):
        opened_with(format="protossl-rad-label-set-v1")
    with pytest.raises(ValueError, match="checksum in its provenance"):
        opened_with(files={DATA_FILE: "0" * 64})
    with pytest.raises(ValueError, match="image_set_sha256"):
        opened_with(image_set_sha256="0" * 64)
    with pytest.raises(ValueError, match="its provenance"):
        opened_with(datasets={"mimic-cxr": {}, "rexgradient": {}})
    with pytest.raises(ValueError, match="unknown data manifest role"):
        opened_with(role="finetune")
    # pretraining and downstream datasets never mix
    with pytest.raises(ValueError, match="a downstream manifest can't list"):
        opened_with(role="downstream")
    assert opened_with().role == "pretrain"


def test_downstream_manifest_lists_only_downstream_datasets(tmp_path, monkeypatch):
    brax = [dict(r, dataset="brax") for r in MIMIC]
    sha = write_manifest(tmp_path / "brax", brax, role="downstream")
    assert open_data_manifest(str(tmp_path / "brax"), sha).datasets == ["brax"]
    sha = write_manifest(tmp_path / "pre", brax, role="pretrain")
    with pytest.raises(ValueError, match="a pretrain manifest can't list"):
        open_data_manifest(str(tmp_path / "pre"), sha)
    monkeypatch.setattr(_data_manifest, "DOWNSTREAM_DATASETS", [])
    with pytest.raises(ValueError, match="a downstream manifest can't list"):
        open_data_manifest(str(tmp_path / "brax"), file_sha256(tmp_path / "brax" / DATA_FILE))


def load(manifest, name="mimic-cxr", split="train", **kwargs):
    m, roots = manifest
    return ManifestCXRDataset(manifest=m, name=name, dataset_path=roots[name], split=split, use_cache=False, **kwargs)


def test_manifest_dataset_split_labels_and_ids(manifest):
    ds = load(manifest)
    assert list(ds._df["image_id"]) == ["m1", "m2", "m4", "m6", "m7"]
    assert ds.label_names == LABELS
    assert ds.labels.tolist() == [[1, 0], [0, UNKNOWN_LABEL], [1, 1], [0, 0], [1, 0]]
    # ids over every image of the dataset in the manifest (all splits), sorted by image_id / patient id
    assert ds.sample_ids.tolist() == [0, 1, 3, 5, 6]
    assert ds.source_ids.tolist() == [1, 1, 3, 4, 4]  # p0 (test) is 0, p2 (val) is 2
    assert load(manifest, split="val").sample_ids.tolist() == [2]
    item = ds[2]
    assert item["image"].size == (33, 40) and item["image"].mode == "RGB"
    assert item["label"].tolist() == [1, 1] and int(item["sample_id"]) == 3
    assert load(manifest, label_subset=["Edema"]).labels.tolist() == [[0], [UNKNOWN_LABEL], [1], [0], [0]]
    with pytest.raises(ValueError, match="not in the current label set"):
        load(manifest, label_subset=["Fracture"])
    with pytest.raises(ValueError, match="lists no brax images"):
        ManifestCXRDataset(manifest=manifest[0], name="brax", dataset_path="/b", split="train", use_cache=False)


def test_manifest_dataset_train_subsets(manifest):
    assert list(load(manifest, train_subset=2)._df["image_id"]) == ["m1", "m6"]
    # nested: subset 4 contains subset 2
    assert list(load(manifest, train_subset=4)._df["image_id"]) == ["m1", "m2", "m6", "m7"]
    # ids are those of the whole dataset, not of the subset
    assert load(manifest, train_subset=2).sample_ids.tolist() == [0, 5]
    with pytest.raises(ValueError, match=r"one of \[2, 4\]"):
        load(manifest, train_subset=3)
    with pytest.raises(ValueError, match="for the train split"):
        load(manifest, split="val", train_subset=2)


def test_make_manifest_dataset(manifest):
    m, roots = manifest
    ordered = {"rexgradient": roots["rexgradient"], "mimic-cxr": roots["mimic-cxr"]}
    ds = make_manifest_dataset(m, dataset_paths=ordered, split="test", use_cache=False)
    assert [d.name for d in ds.datasets] == ["rexgradient", "mimic-cxr"]  # the order given
    assert len(ds) == 2 and torch.equal(ds[0]["label"], torch.tensor([1, 1]))
    with pytest.raises(ValueError, match="got dataset paths for"):
        make_manifest_dataset(m, dataset_paths={"mimic-cxr": roots["mimic-cxr"]}, split="train", use_cache=False)
