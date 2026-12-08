import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from protossl_rad.datasets import file_sha256
from protossl_rad.datasets.cxr import (
    CHEXBERT_LABELS,
    DATA_COLUMNS,
    ManifestCXRDataset,
    make_manifest_dataset,
    open_data_manifest,
)
from protossl_rad.datasets.cxr import _data_manifest, _manifest_labels
from protossl_rad.datasets.cxr._data_manifest import (
    DATA_FILE,
    DATA_MANIFEST_FORMAT,
    PROVENANCE_FILE,
    data_table_bytes,
    image_set_sha256,
    read_data_table,
)
from protossl_rad.datasets.cxr._manifest_labels import ENCODINGS, read_raw_labels

NAN = np.nan
LABELS = ["Cardiomegaly", "Edema"]


def image_rows(dataset: str, rows: list[tuple]) -> list[dict]:
    # rows: (image_id, patient, split, train_subset)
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
        }
        for i, (image_id, patient, split, subset) in enumerate(rows)
    ]


MIMIC = image_rows(
    "mimic-cxr",
    [
        # unsorted on purpose: the canonical table is sorted by dataset and image_id
        ("m3", "p2", "val", None),
        ("m1", "p1", "train", 2),
        ("m2", "p1", "train", 4),
        ("m4", "p3", "train", None),
        ("m5", "p0", "test", None),
        ("m6", "p4", "train", 2),
        ("m7", "p4", "train", 4),
    ],
)
REX = image_rows("rexgradient", [("r1", "q1", "train", None), ("r2", "q2", "test", None)])
# raw CheXbert labels per study (Cardiomegaly, Edema): 1 / 0 / -1 uncertain / NaN not mentioned
RAW = {
    "mimic-cxr": {"p0_s1": (0, 0), "p1_s1": (1, -1), "p2_s1": (NAN, 1), "p3_s1": (1, 1), "p4_s1": (-1, 0)},
    "rexgradient": {"q1_s1": (0, NAN), "q2_s1": (1, 1)},
}


def read_csv_labels(path: str, *, index: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype={index: str}).set_index(index)


@pytest.fixture(autouse=True)
def csv_reader(monkeypatch):
    # a toy reader for the toy label files
    monkeypatch.setitem(_manifest_labels.READERS, "test-csv", read_csv_labels)


def write_raw(path: Path, raw: dict, index="study_id"):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(raw.values()), index=pd.Index(list(raw), name=index), columns=LABELS).to_csv(path)


def write_manifest(root: Path, rows: list[dict], *, role="pretrain", label_sets=None, **provenance) -> str:
    # a data manifest directory as the builder publishes it, returns the provenance.json sha256. label_sets: name ->
    # entry, default one "toy" set whose labels (RAW) are under sources/
    root.mkdir(parents=True)
    table = pd.DataFrame(rows)
    datasets = sorted(set(table["dataset"]))
    (root / DATA_FILE).write_bytes(data_table_bytes(table))
    if label_sets is None:
        sources = {}
        for name in datasets:
            rel = f"sources/{name}/labels.csv"
            write_raw(root / rel, RAW[name])
            sources[name] = {
                "root": "manifest",
                "path": rel,
                "reader": "test-csv",
                "reader_args": {"index": "study_id"},
                "files": {rel: file_sha256(root / rel)},
            }
        label_sets = {
            "toy": {
                "label_names": LABELS,
                "key": "study_id",
                "coding": "chexbert",
                "encoding": "chexbert-uncertain-negative",
                "datasets": sources,
            }
        }
    out = {
        "format": DATA_MANIFEST_FORMAT,
        "role": role,
        "datasets": {name: {} for name in datasets},
        "image_set_sha256": image_set_sha256(table),
        "label_sets": label_sets,
        "files": {str(p.relative_to(root)): file_sha256(p) for p in sorted(root.rglob("*")) if p.is_file()},
        **provenance,
    }
    data = json.dumps(out).encode()
    (root / PROVENANCE_FILE).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def write_images(root: Path, rows: list[dict]):
    for r in rows:
        path = root / r["rel_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((r["height"], r["width"]), 7, dtype=np.uint8)).save(path)


@pytest.fixture
def manifest(tmp_path):
    write_manifest(tmp_path / "manifest", MIMIC + REX)
    roots = {"mimic-cxr": tmp_path / "mimic", "rexgradient": tmp_path / "rex"}
    write_images(roots["mimic-cxr"], MIMIC)
    write_images(roots["rexgradient"], REX)
    return open_data_manifest(str(tmp_path / "manifest")), {k: str(v) for k, v in roots.items()}


def test_data_table_canonical_and_round_trip(tmp_path):
    data = data_table_bytes(pd.DataFrame(MIMIC + REX))
    # the same rows in another order and with other dtypes give the same bytes
    shuffled = pd.DataFrame(list(reversed(MIMIC + REX))).astype({"width": float})
    assert data_table_bytes(shuffled) == data
    lines = data.decode().splitlines()
    assert lines[0] == ",".join(DATA_COLUMNS)
    assert lines[1] == "mimic-cxr,m1,p1,p1_s1,train,PA,frontal,img/m1.png,31,40,2"
    assert lines[4] == "mimic-cxr,m4,p3,p3_s1,train,PA,frontal,img/m4.png,33,40,"  # no subset: blank
    (tmp_path / "data.csv").write_bytes(data)
    table = read_data_table(tmp_path / "data.csv")
    assert str(table["train_subset"].dtype) == "Int64" and table["width"].dtype.kind == "i"
    assert data_table_bytes(table) == data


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
        data_table_bytes(pd.DataFrame(rows))


def test_read_data_table_rejects_unsorted_and_columns(tmp_path):
    lines = data_table_bytes(pd.DataFrame(MIMIC)).decode().splitlines(keepends=True)
    (tmp_path / "unsorted.csv").write_text(lines[0] + lines[2] + lines[1] + "".join(lines[3:]))
    with pytest.raises(ValueError, match="isn't sorted"):
        read_data_table(tmp_path / "unsorted.csv")
    (tmp_path / "labelled.csv").write_text(lines[0].rstrip() + ",Edema\n" + lines[1].rstrip() + ",1\n")
    with pytest.raises(ValueError, match="expected"):
        read_data_table(tmp_path / "labelled.csv")


def test_open_data_manifest(manifest):
    m, _ = manifest
    assert m.role == "pretrain" and m.datasets == ["mimic-cxr", "rexgradient"]
    assert m.train_subset_sizes == [2, 4] and list(m.label_sets) == ["toy"]
    assert m.sha256 == file_sha256(Path(m.root) / PROVENANCE_FILE)
    assert len(m.label_set_id("toy")) == 64
    with pytest.raises(ValueError, match="has no label set"):
        m.label_set("chexbert14")


def test_open_data_manifest_checks_data_csv(tmp_path):
    root = tmp_path / "m"
    write_manifest(root, MIMIC)
    (root / DATA_FILE).write_bytes(data_table_bytes(pd.DataFrame(MIMIC[1:])))
    with pytest.raises(ValueError, match="checksum in its provenance"):
        open_data_manifest(str(root))


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"format": "protossl-rad-label-set-v1"}, "is not a"),
        ({"image_set_sha256": "0" * 64}, "image_set_sha256"),
        ({"datasets": {"mimic-cxr": {}, "rexgradient": {}}}, "its provenance"),
        ({"role": "finetune"}, "unknown data manifest role"),
        # pretraining and downstream datasets never mix
        ({"role": "downstream"}, "a downstream manifest can't list"),
    ],
)
def test_open_data_manifest_checks_provenance(tmp_path, changes, match):
    root = tmp_path / "m"
    write_manifest(root, MIMIC)
    provenance = json.loads((root / PROVENANCE_FILE).read_text())
    data = json.dumps({**provenance, **changes}).encode()
    (root / PROVENANCE_FILE).write_bytes(data)
    with pytest.raises(ValueError, match=match):
        open_data_manifest(str(root))


def toy_entry(**changes) -> dict:
    src = {"root": "manifest", "path": "sources/l.csv", "reader": "test-csv", "files": {"sources/l.csv": "0" * 64}}
    entry = {
        "label_names": LABELS,
        "key": "study_id",
        "coding": "chexbert",
        "encoding": "chexbert-uncertain-negative",
        "datasets": {"mimic-cxr": src},
    }
    for k, v in changes.items():
        if k in {*src, "reader_args", "release"}:
            src = {**src, k: v}
            entry["datasets"] = {"mimic-cxr": src}
        else:
            entry[k] = v
    return entry


@pytest.mark.parametrize(
    "entry, match",
    [
        (toy_entry(label_names=["Edema", "Edema"]), "distinct label names"),
        (toy_entry(key="patient_id"), "has key"),
        (toy_entry(coding="padchest"), "has coding"),
        (toy_entry(encoding="chexbert-v0"), "has encoding"),
        (toy_entry(datasets={}), "covers"),
        (toy_entry(root="share"), "has root"),
        (toy_entry(reader="xml"), "has reader"),
        (toy_entry(files={}), "needs files"),
        (toy_entry(path="../l.csv", files={"../l.csv": "0" * 64}), "relative paths"),
        (toy_entry(files={"sources/other.csv": "0" * 64}), "outside its path"),
        (toy_entry(root="release"), "names a release exactly when"),
        (toy_entry(release="google"), "names a release exactly when"),
    ],
)
def test_open_data_manifest_checks_label_sets(tmp_path, entry, match):
    write_manifest(tmp_path / "m", MIMIC, label_sets={"bad": entry})
    with pytest.raises(ValueError, match=match):
        open_data_manifest(str(tmp_path / "m"))


def test_encoding_coding_must_match(tmp_path):
    write_manifest(tmp_path / "m", MIMIC, label_sets={"bad": toy_entry(coding="binary")})
    with pytest.raises(ValueError, match="doesn't read binary labels"):
        open_data_manifest(str(tmp_path / "m"))


def test_downstream_manifest_lists_only_downstream_datasets(tmp_path, monkeypatch):
    brax = [dict(r, dataset="brax") for r in MIMIC]
    write_manifest(tmp_path / "brax", brax, role="downstream", label_sets={})
    assert open_data_manifest(str(tmp_path / "brax")).datasets == ["brax"]
    write_manifest(tmp_path / "pre", brax, role="pretrain", label_sets={})
    with pytest.raises(ValueError, match="a pretrain manifest can't list"):
        open_data_manifest(str(tmp_path / "pre"))
    monkeypatch.setattr(_data_manifest, "DOWNSTREAM_DATASETS", [])
    with pytest.raises(ValueError, match="a downstream manifest can't list"):
        open_data_manifest(str(tmp_path / "brax"))


def load(manifest, name="mimic-cxr", split="train", **kwargs):
    m, roots = manifest
    return ManifestCXRDataset(manifest=m, name=name, dataset_path=roots[name], split=split, use_cache=False, **kwargs)


def test_manifest_dataset_without_labels(manifest, tmp_path):
    ds = load(manifest)
    assert list(ds._df["image_id"]) == ["m1", "m2", "m4", "m6", "m7"]
    assert ds.labels is None and ds.label_names is None and "label" not in ds[0]
    # ids over every image of the dataset in the manifest (all splits), sorted by image_id / patient id
    assert ds.sample_ids.tolist() == [0, 1, 3, 5, 6]
    assert ds.source_ids.tolist() == [1, 1, 3, 4, 4]  # p0 (test) is 0, p2 (val) is 2
    assert load(manifest, split="val").sample_ids.tolist() == [2]
    item = ds[2]
    assert item["image"].size == (33, 40) and item["image"].mode == "RGB" and int(item["sample_id"]) == 3
    # without labels, the label files aren't read at all
    for f in (Path(manifest[0].root) / "sources").rglob("*.csv"):
        f.write_text("corrupt")
    assert len(load(manifest)) == 5
    with pytest.raises(ValueError, match="lists no brax images"):
        ManifestCXRDataset(manifest=manifest[0], name="brax", dataset_path="/b", split="train", use_cache=False)
    with pytest.raises(ValueError, match="need a label_set"):
        load(manifest, label_subset=["Edema"])
    with pytest.raises(ValueError, match="need a label_set"):
        load(manifest, label_releases={"r": "/r"})


def test_manifest_dataset_labels(manifest):
    ds = load(manifest, label_set="toy")
    assert ds.label_names == LABELS
    # raw per study -> uncertain-negative targets per image: m1 m2 (p1), m4 (p3), m6 m7 (p4)
    assert ds.labels.tolist() == [[1, 0], [1, 0], [1, 1], [0, 0], [0, 0]]
    assert ds[2]["label"].tolist() == [1, 1]
    assert load(manifest, split="val", label_set="toy").labels.tolist() == [[0, 1]]
    assert load(manifest, label_set="toy", label_subset=["Edema"]).labels.tolist() == [[0], [0], [1], [0], [0]]
    with pytest.raises(ValueError, match="not in the current label set"):
        load(manifest, label_set="toy", label_subset=["Fracture"])
    with pytest.raises(ValueError, match="has no label set"):
        load(manifest, label_set="chexbert14")


def test_manifest_dataset_checks_label_files(manifest):
    m, _ = manifest
    path = Path(m.root) / "sources" / "mimic-cxr" / "labels.csv"
    path.chmod(0o644)
    raw = dict(RAW["mimic-cxr"])
    del raw["p4_s1"]
    write_raw(path, raw)
    with pytest.raises(ValueError, match="differs from the label file"):
        load(manifest, label_set="toy")
    # another dataset's label file isn't read
    assert len(load(manifest, name="rexgradient", split="test", label_set="toy")) == 1


def test_manifest_dataset_needs_labels_for_every_image(tmp_path):
    root = tmp_path / "m"
    write_manifest(root, MIMIC)
    raw = dict(RAW["mimic-cxr"])
    del raw["p2_s1"]  # the val image's study, missing for the train split too: a set covers all images
    rel = "sources/mimic-cxr/labels.csv"
    write_raw(root / rel, raw)
    provenance = json.loads((root / PROVENANCE_FILE).read_text())
    provenance["label_sets"]["toy"]["datasets"]["mimic-cxr"]["files"][rel] = file_sha256(root / rel)
    data = json.dumps(provenance).encode()
    (root / PROVENANCE_FILE).write_bytes(data)
    m = open_data_manifest(str(root))
    with pytest.raises(ValueError, match="no labels for 1 mimic-cxr images"):
        ManifestCXRDataset(manifest=m, name="mimic-cxr", dataset_path="/m", split="train", label_set="toy")


def test_raw_labels_must_follow_their_coding(tmp_path):
    rel = "sources/l.csv"
    write_raw(tmp_path / rel, {"p1_s1": (2, 0)})
    entry = toy_entry(files={rel: file_sha256(tmp_path / rel)}, reader_args={"index": "study_id"})
    with pytest.raises(ValueError, match="not chexbert-coded"):
        read_raw_labels(entry, "mimic-cxr", manifest_root=str(tmp_path), dataset_path="/m")


def test_manifest_dataset_train_subsets(manifest):
    assert list(load(manifest, train_subset=2)._df["image_id"]) == ["m1", "m6"]
    # nested: subset 4 contains subset 2
    assert list(load(manifest, train_subset=4)._df["image_id"]) == ["m1", "m2", "m6", "m7"]
    # ids are those of the whole dataset, not of the subset
    assert load(manifest, train_subset=2).sample_ids.tolist() == [0, 5]
    assert load(manifest, train_subset=2, label_set="toy").labels.tolist() == [[1, 0], [0, 0]]
    with pytest.raises(ValueError, match=r"one of \[2, 4\]"):
        load(manifest, train_subset=3)
    with pytest.raises(ValueError, match="for the train split"):
        load(manifest, split="val", train_subset=2)


def test_make_manifest_dataset(manifest):
    m, roots = manifest
    ordered = {"rexgradient": roots["rexgradient"], "mimic-cxr": roots["mimic-cxr"]}
    ds = make_manifest_dataset(m, dataset_paths=ordered, split="test", label_set="toy", use_cache=False)
    assert [d.name for d in ds.datasets] == ["rexgradient", "mimic-cxr"]  # the order given
    assert len(ds) == 2 and torch.equal(ds[0]["label"], torch.tensor([1, 1]))
    with pytest.raises(ValueError, match="got dataset paths for"):
        make_manifest_dataset(m, dataset_paths={"mimic-cxr": roots["mimic-cxr"]}, split="train", use_cache=False)


def test_encodings_are_pinned():
    # an encoding name is a fixed rule: if this fails, add a new encoding instead of changing one
    expected = {
        "chexbert-uncertain-negative": ([1.0, 0.0, -1.0, NAN], [1, 0, 0, 0]),
        "binary": ([1.0, 0.0, NAN], [1, 0, -1]),
    }
    assert sorted(ENCODINGS) == sorted(expected)
    for name, (raw, values) in expected.items():
        assert ENCODINGS[name][1](pd.DataFrame({"a": raw}))["a"].tolist() == values


def test_labrag_reader(tmp_path):
    # the LaB-RAG export reader combines findings and impression (as `_report_labels`), keyed by study id
    from test_report_labels import SECTIONS, write_export

    root = tmp_path / "toy"
    write_export(root, "toy", SECTIONS)
    raw = _manifest_labels.READERS["labrag-report-labels"](str(root), dataset="toy")
    assert list(raw.index) == ["s1", "s2", "s3"] and list(raw.columns) == CHEXBERT_LABELS
    assert raw.loc["s1", "Cardiomegaly"] == 1 and np.isnan(raw.loc["s1", "No Finding"])
    assert raw.loc["s3", "Enlarged Cardiomediastinum"] == -1


def test_brax_reader(tmp_path):
    # raw spreadsheet values per image, keyed as BraxDataset's image ids
    labels = {label: [NAN, 1.0] for label in CHEXBERT_LABELS} | {"Cardiomegaly": [-1.0, 0.0]}
    pd.DataFrame(
        {"PngPath": ["images/id_1/Study_a/Series_b/image-x.png", "images/id_2/Study_c/Series_d/image-y.png"], **labels}
    ).to_csv(tmp_path / "s.csv")
    raw = _manifest_labels.READERS["brax-spreadsheet"](str(tmp_path / "s.csv"))
    assert list(raw.index) == ["image-x", "image-y"] and raw.index.name == "image_id"
    assert raw["Cardiomegaly"].tolist() == [-1.0, 0.0] and np.isnan(raw.loc["image-x", "Edema"])


def test_manifest_dataset_labels_from_a_label_release(tmp_path, monkeypatch):
    # labels published apart from the images: read from the release root the run gives, checked by sha256
    release = tmp_path / "release"
    rel = "four/labels.csv"
    write_raw(release / rel, {"m1": (1, 0), "m2": (0, 1)}, index="image_id")
    rows = MIMIC[1:3]
    entry = {
        "label_names": LABELS,
        "key": "image_id",
        "coding": "binary",
        "encoding": "binary",
        "datasets": {
            "mimic-cxr": {
                "root": "release",
                "release": "toy-release",
                "path": "four",
                "reader": "test-csv",
                "reader_args": {"index": "image_id"},
                "files": {rel: file_sha256(release / rel)},
            }
        },
    }
    write_manifest(tmp_path / "m", rows, label_sets={"four": entry})
    m = open_data_manifest(str(tmp_path / "m"))
    assert _manifest_labels.label_releases(entry) == ["toy-release"]
    common = dict(manifest=m, name="mimic-cxr", dataset_path="/m", split="train", use_cache=False, label_set="four")
    with pytest.raises(ValueError, match="reads label releases"):
        ManifestCXRDataset(**common)
    with pytest.raises(ValueError, match="reads label releases"):
        ManifestCXRDataset(**common, label_releases={"toy-release": str(release), "other": "/o"})

    def read_dir(path: str, *, index: str) -> pd.DataFrame:
        return read_csv_labels(f"{path}/labels.csv", index=index)

    monkeypatch.setitem(_manifest_labels.READERS, "test-csv", read_dir)
    ds = ManifestCXRDataset(**common, label_releases={"toy-release": str(release)})
    assert ds.labels.tolist() == [[1, 0], [0, 1]]
    (release / rel).write_text("image_id,Cardiomegaly,Edema\nm1,1,1\nm2,0,1\n")
    with pytest.raises(ValueError, match="differs from the label file"):
        ManifestCXRDataset(**common, label_releases={"toy-release": str(release)})
