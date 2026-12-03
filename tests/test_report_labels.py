import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from protossl_rad.datasets import _utils, metadata_build_disabled
from protossl_rad.datasets.cxr import MANIFEST_COLUMNS, BaseCXRDataset, make_pretrain_dataset, read_image_manifest
from protossl_rad.datasets.cxr._report_labels import (
    CHEXBERT_LABELS,
    combine_sections,
    encode_report_labels,
    get_report_labels,
)

NAN = np.nan
EC, CM, SD, NF = "Enlarged Cardiomediastinum", "Cardiomegaly", "Support Devices", "No Finding"


def section(rows: dict[str, dict[str, float]]) -> pd.DataFrame:
    # study id -> {label: CheXbert value}, unlisted labels not mentioned
    values = [[r.get(label, NAN) for label in CHEXBERT_LABELS] for r in rows.values()]
    return pd.DataFrame(values, index=pd.Index(list(rows), dtype=object), columns=CHEXBERT_LABELS, dtype=float)


def test_combine_sections():
    findings = section(
        {
            "a": {EC: 0.0, CM: -1.0, NF: 1.0},
            "b": {EC: 1.0, SD: 1.0, NF: 1.0},
            "c": {CM: 0.0},
        }
    )
    impression = section(
        {
            "a": {EC: -1.0, CM: 1.0, SD: 0.0},
            "b": {EC: 0.0, NF: 1.0},
            "d": {SD: 1.0, NF: 1.0},
        }
    )
    out = combine_sections([findings, impression])
    assert list(out.index) == ["a", "b", "c", "d"]  # studies with either section
    assert list(out.columns) == CHEXBERT_LABELS
    # positive beats uncertain beats negative beats not mentioned
    assert out.loc["a", EC] == -1 and out.loc["a", CM] == 1 and out.loc["b", EC] == 1 and out.loc["c", CM] == 0
    assert np.isnan(out.loc["c", EC])
    # a finding positive in either section clears No Finding, a device doesn't
    assert np.isnan(out.loc["a", NF]) and np.isnan(out.loc["b", NF])
    assert out.loc["d", NF] == 1 and out.loc["d", SD] == 1
    assert encode_report_labels(out).loc["a", [EC, CM, SD]].tolist() == [0, 1, 0]


def write_export(root, dataset: str, sections: dict[str, pd.DataFrame]):
    for name, table in sections.items():
        d = root / name / "chexbert14"
        d.mkdir(parents=True)
        table.rename_axis("study_id").reset_index().to_csv(d / "labels.csv", index=False)
        manifest = {
            "config": {"stage": "labels", "dataset": dataset, "section": name, "labeler": "chexbert14"},
            "outputs": {"labels.csv": hashlib.sha256((d / "labels.csv").read_bytes()).hexdigest()},
        }
        (d / "manifest.json").write_text(json.dumps(manifest))


SECTIONS = {
    "findings": section({"s1": {CM: 1.0}, "s2": {NF: 1.0}}),
    "impression": section({"s1": {CM: 0.0, NF: 1.0}, "s3": {EC: -1.0}}),
}


@pytest.fixture
def export(tmp_path, monkeypatch):
    monkeypatch.setattr(_utils, "CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "labels" / "toy"
    write_export(root, "toy", SECTIONS)
    return root


def test_get_report_labels(export, tmp_path):
    labels = get_report_labels(str(export), dataset="toy", cache_name="toy")
    expected = combine_sections(list(SECTIONS.values()))
    pd.testing.assert_frame_equal(labels, expected, check_names=False, check_index_type=False)
    # a copy elsewhere is a cache hit: the key is the files' checksums, not their path
    copy = tmp_path / "copy"
    shutil.copytree(export, copy)
    with metadata_build_disabled():
        pd.testing.assert_frame_equal(get_report_labels(str(copy), dataset="toy", cache_name="toy"), labels)
    with pytest.raises(ValueError, match="expected"):
        get_report_labels(str(export), dataset="other", cache_name="toy")


def test_get_report_labels_checks_sha(export):
    with open(export / "impression" / "chexbert14" / "labels.csv", "a") as f:
        f.write("s4,,,,,,,,,,,,,,1.0\n")
    with pytest.raises(ValueError, match="sha256"):
        get_report_labels(str(export), dataset="toy", cache_name="toy")


class ToyDataset(BaseCXRDataset):
    name = "toy"
    report_labels_dataset = "toy"

    def __init__(
        self, *, dataset_path, split, views=None, min_short_edge=None, report_labels_path=None, image_manifest=None, **_
    ):
        # s1: two frontals and a lateral, s2: one frontal, s4: no labelled section; i6 is the only val image
        rows = [("s1", "PA"), ("s1", "AP"), ("s1", "LATERAL"), ("s2", "AP"), ("s3", "PA"), ("s4", "PA"), ("s5", "PA")]
        df = pd.DataFrame(
            {
                "image_id": [f"i{i}" for i in range(len(rows))],
                "patient_id": [study for study, _ in rows],
                "study_id": [study for study, _ in rows],
                "split": ["train"] * 6 + ["val"],
                "view_raw": [view for _, view in rows],
                "rel_path": [f"i{i}.png" for i in range(len(rows))],
                "width": 600,
                "height": 700,
            }
        )
        self._setup(
            full_df=df,
            dataset_path=dataset_path,
            split=split,
            views=views,
            min_short_edge=min_short_edge,
            transform=None,
            as_rgb=True,
            use_cache=False,
            build_cache=False,
            report_labels_path=report_labels_path,
            image_manifest=image_manifest,
        )


def test_dataset_report_labels(export, tmp_path):
    common = dict(dataset_path=str(tmp_path), split="train", views=("frontal",))
    unlabelled = ToyDataset(**common)
    assert unlabelled.labels is None and len(unlabelled) == 5
    ds = ToyDataset(**common, report_labels_path=str(export))
    # only frontals of labelled studies, each image gets its study's labels
    assert list(ds._df["image_id"]) == ["i0", "i1", "i3", "i4"]
    assert ds.label_names == CHEXBERT_LABELS
    nf, cm = CHEXBERT_LABELS.index(NF), CHEXBERT_LABELS.index(CM)
    assert ds.labels.shape == (4, 14) and ds.labels[:2, cm].tolist() == [1, 1] and ds.labels[:2, nf].tolist() == [0, 0]
    assert ds.labels[2, nf] == 1 and int(ds.labels[3].sum()) == 0  # uncertain counts as negative


def test_dataset_report_labels_unknown_study(tmp_path, monkeypatch):
    monkeypatch.setattr(_utils, "CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "labels"
    write_export(root, "toy", {"findings": section({"s9": {CM: 1.0}}), "impression": section({})})
    with pytest.raises(AssertionError, match="not in toy metadata"):
        ToyDataset(dataset_path=str(tmp_path), split="train", report_labels_path=str(root))


def test_make_pretrain_dataset_needs_labels_for_all():
    with pytest.raises(ValueError, match="expected every dataset"):
        make_pretrain_dataset(
            dataset_paths={"mimic-cxr": "/m", "rexgradient": "/r"}, report_labels_paths={"mimic-cxr": "/l"}
        )


def write_manifest(path, rows):
    # rows: (dataset, image_id, study_id, split)
    pd.DataFrame(rows, columns=MANIFEST_COLUMNS).to_csv(path, index=False)
    read_image_manifest.cache_clear()
    return str(path)


def test_dataset_image_manifest(tmp_path):
    manifest = write_manifest(
        tmp_path / "m.csv",
        [
            ("toy", "i0", "s1", "train"),
            ("toy", "i3", "s2", "train"),
            ("toy", "i6", "s5", "val"),
            ("other", "x", "y", "train"),
        ],
    )
    common = dict(dataset_path=str(tmp_path), image_manifest=manifest)
    assert list(ToyDataset(split="train", **common)._df["image_id"]) == ["i0", "i3"]
    assert list(ToyDataset(split="val", **common)._df["image_id"]) == ["i6"]
    assert len(ToyDataset(split="test", **common)) == 0
    # another filter dropping a listed image is an error, not a silently smaller set
    lateral_only = write_manifest(tmp_path / "lat.csv", [("toy", "i2", "s1", "train")])
    with pytest.raises(ValueError, match="excluded by the views"):
        ToyDataset(dataset_path=str(tmp_path), split="train", views=("frontal",), image_manifest=lateral_only)


@pytest.mark.parametrize(
    "rows, error, match",
    [
        ([("toy", "i9", "s9", "train")], AssertionError, "not in toy metadata"),
        ([("toy", "i0", "s1", "val")], AssertionError, "study or split"),
        ([("toy", "i0", "s2", "train")], AssertionError, "study or split"),
        ([("other", "x", "y", "train")], ValueError, "lists no toy images"),
    ],
)
def test_dataset_image_manifest_mismatch(tmp_path, rows, error, match):
    manifest = write_manifest(tmp_path / "m.csv", rows)
    with pytest.raises(error, match=match):
        ToyDataset(dataset_path=str(tmp_path), split="train", image_manifest=manifest)


def test_make_pretrain_dataset_manifest_datasets(tmp_path):
    manifest = write_manifest(tmp_path / "m.csv", [("mimic-cxr", "a", "b", "train")])
    with pytest.raises(ValueError, match="expected exactly"):
        make_pretrain_dataset(dataset_paths={"mimic-cxr": "/m", "rexgradient": "/r"}, image_manifest=manifest)


@pytest.fixture
def toy_pretrain(export, tmp_path, monkeypatch):
    # ToyDataset registered as a pretraining dataset, with a metadata source file and the toy export
    from protossl_rad.datasets import cxr

    monkeypatch.setitem(cxr.DATASETS, "toy", ToyDataset)
    monkeypatch.setattr(cxr, "PRETRAIN_DATASETS", [*cxr.PRETRAIN_DATASETS, "toy"])
    monkeypatch.setattr(ToyDataset, "metadata_files", ("meta.csv",), raising=False)
    root = tmp_path / "toy-root"
    root.mkdir()
    (root / "meta.csv").write_text("a\n1\n")
    return {"toy": str(root)}, str(export)


def test_label_set_build_open_verify(toy_pretrain, tmp_path, capsys):
    import argparse
    import os

    from protossl_rad.datasets.cxr import open_label_set
    from protossl_rad.tools import build_label_set as tool

    dataset_paths, export = toy_pretrain
    out = tmp_path / "label-sets" / "toy-v1"
    tool.build(argparse.Namespace(out=str(out), report_labels=[["toy", export]], allow_dirty=True), dataset_paths)
    assert sorted(p.name for p in out.iterdir()) == ["export", "images.csv", "provenance.json"]
    assert not os.access(out / "images.csv", os.W_OK)
    assert list(out.parent.iterdir()) == [out]  # no temp directory left behind

    label_set = open_label_set(str(out))
    assert label_set.report_labels_paths == {"toy": str(out / "export" / "toy")}
    provenance = label_set.provenance
    assert provenance["counts"] == {"toy": {"train": {"images": 4, "studies": 3}}}
    assert provenance["datasets"]["toy"]["report_labels"]["combined"]["n_studies"] == 3
    with pytest.raises(ValueError, match="expected"):
        open_label_set(str(out), images_sha256="0" * 64)

    # a run given the label set sees its images and labels
    ds = make_pretrain_dataset(
        dataset_paths={"toy": dataset_paths["toy"]},
        image_manifest=label_set.image_manifest,
        report_labels_paths=label_set.report_labels_paths,
    )
    assert len(ds) == 4 and ds.datasets[0].labels.shape == (4, 14)

    tool.verify(argparse.Namespace(label_set=str(out)), dataset_paths)
    assert "OK, 4 images reproduced" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="never overwritten"):
        tool.build(argparse.Namespace(out=str(out), report_labels=[["toy", export]], allow_dirty=True), dataset_paths)

    # a changed source dataset table fails verification
    (tmp_path / "toy-root" / "meta.csv").write_text("a\n2\n")
    with pytest.raises(SystemExit):
        tool.verify(argparse.Namespace(label_set=str(out)), dataset_paths)
    assert "meta.csv differs" in capsys.readouterr().out
