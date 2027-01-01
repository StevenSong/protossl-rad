import argparse
import json
import os

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from test_brax import brax_root  # noqa: F401 (fixture)
from test_report_labels import ToyDataset, export, toy_pretrain  # noqa: F401 (fixtures)

from protossl_rad.datasets import file_sha256
from protossl_rad.datasets.cxr import CHEXBERT_LABELS, ManifestCXRDataset, open_data_manifest
from protossl_rad.datasets.cxr import _brax_dataset, _chestxray14_dataset, _padchest_dataset, _splits, _vindr_dataset
from protossl_rad.tools import build_data_manifest as tool

CM = CHEXBERT_LABELS.index("Cardiomegaly")



def build_args(out, recipe, report_labels=None):
    return argparse.Namespace(out=str(out), recipe=recipe, report_labels=report_labels, allow_dirty=True)


def test_pretrain_build_open_verify(toy_pretrain, tmp_path, capsys, monkeypatch):  # noqa: F811
    dataset_paths, export_dir = toy_pretrain
    out = tmp_path / "data-manifests" / "toy-v1"
    tool.build(build_args(out, "pretrain", [["toy", export_dir]]), dataset_paths)
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    assert files == [
        "data.csv",
        "provenance.json",
        "sources/toy/findings/chexbert14/labels.csv",
        "sources/toy/findings/chexbert14/manifest.json",
        "sources/toy/impression/chexbert14/labels.csv",
        "sources/toy/impression/chexbert14/manifest.json",
    ]
    assert not os.access(out / "data.csv", os.W_OK)
    assert list(out.parent.iterdir()) == [out]  # no temp directory left behind

    m = open_data_manifest(str(out))
    provenance = m.provenance
    assert m.role == "pretrain" and provenance["recipe"] == "pretrain"
    # frontal images of labelled studies (s4 and the val image's s5 have no labels)
    assert list(m.table["image_id"]) == ["i0", "i1", "i3", "i4"] and m.table["train_subset"].isna().all()
    assert provenance["counts"]["images"] == {"toy": {"train": {"images": 4, "studies": 3, "patients": 3}}}
    meta = f"{dataset_paths['toy']}/meta.csv"
    assert provenance["datasets"]["toy"]["release_files"] == {"meta.csv": file_sha256(meta)}
    entry = m.label_set("chexbert14")
    assert entry["key"] == "study_id" and entry["encoding"] == "chexbert-uncertain-negative"
    assert entry["datasets"]["toy"]["root"] == "manifest" and entry["datasets"]["toy"]["path"] == "sources/toy"
    counts = provenance["counts"]["labels"]["chexbert14"]["toy"]["train"]
    assert counts["Cardiomegaly"]["positive"] == 2 and counts["Enlarged Cardiomediastinum"]["uncertain"] == 1

    # a run sees the images and the labels encoded from the copied export
    common = dict(manifest=m, name="toy", dataset_path=dataset_paths["toy"], use_cache=False)
    ds = ManifestCXRDataset(**common, split="train", label_set="chexbert14")
    assert ds.labels.shape == (4, 14) and ds.labels[:2, CM].tolist() == [1, 1] and int(ds.labels[3].sum()) == 0

    tool.verify(argparse.Namespace(manifest=str(out)), dataset_paths)
    assert "OK, 4 images reproduced" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="never overwritten"):
        tool.build(build_args(out, "pretrain", [["toy", export_dir]]), dataset_paths)

    # other code selecting other images fails verification
    with monkeypatch.context() as mp:
        mp.setattr(tool, "PRETRAIN_VIEWS", ("frontal", "lateral"))
        with pytest.raises(SystemExit):
            tool.verify(argparse.Namespace(manifest=str(out)), dataset_paths)
    assert "re-derived data.csv differs" in capsys.readouterr().out

    # a changed release table fails verification
    (tmp_path / "toy-root" / "meta.csv").write_text("a\n2\n")
    with pytest.raises(SystemExit):
        tool.verify(argparse.Namespace(manifest=str(out)), dataset_paths)
    assert "release files differ" in capsys.readouterr().out


def test_pretrain_needs_report_labels_for_every_dataset(toy_pretrain, tmp_path):  # noqa: F811
    dataset_paths, _ = toy_pretrain
    with pytest.raises(SystemExit, match="--report-labels must name every"):
        tool.build(build_args(tmp_path / "m", "pretrain"), dataset_paths)


def test_recipes_check_their_datasets(toy_pretrain, tmp_path):  # noqa: F811
    with pytest.raises(SystemExit, match="takes pretraining datasets"):
        tool.build(build_args(tmp_path / "a", "pretrain", [["brax", "/l"]]), {"brax": "/b"})
    with pytest.raises(SystemExit, match="takes --dataset brax only"):
        tool.build(build_args(tmp_path / "b", "brax"), {"mimic-cxr": "/m"})
    with pytest.raises(SystemExit, match="takes no --report-labels"):
        tool.build(build_args(tmp_path / "c", "brax", [["brax", "/l"]]), {"brax": "/b"})


def test_brax_build_open_verify(brax_root, tmp_path, capsys, monkeypatch):  # noqa: F811
    # toy images are 24x20: keep >= 20, and shrink one frontal image below that
    monkeypatch.setattr(tool, "PRETRAIN_MIN_SHORT_EDGE", 20)
    monkeypatch.setattr(_brax_dataset, "TRAIN_SUBSET_SIZES", (64, 32))
    small = "images/id_0005/Study_5/Series_0/image-5-0.png"
    Image.fromarray(np.zeros((10, 12), dtype=np.uint8)).save(f"{brax_root}/{small}")
    (tmp_path / "SHA256SUMS.txt").write_text("checksums\n")
    out = tmp_path / "data-manifests" / "brax-v1"
    tool.build(build_args(out, "brax"), {"brax": brax_root})
    assert sorted(p.name for p in out.iterdir()) == ["data.csv", "provenance.json"]  # nothing copied

    m = open_data_manifest(str(out))
    table = m.table
    assert m.role == "downstream" and set(table["view_raw"]) <= {"PA", "AP"}
    assert "image-5-0" not in set(table["image_id"]) and len(table) == 2 * 300 - 1
    assert table.groupby("patient_id")["split"].nunique().max() == 1  # patients never split
    assert m.train_subset_sizes == [32, 64] and set(table.loc[table["train_subset"].notna(), "split"]) == {"train"}
    assert m.provenance["counts"]["images"]["brax"]["train_subsets"] == {"32": 32, "64": 64}
    assert m.provenance["datasets"]["brax"]["release_files"].keys() == {_brax_dataset.METADATA_FILE, "SHA256SUMS.txt"}
    assert sorted(m.label_sets) == ["brax", "brax-non-overlap", "brax-overlap"]
    entry = m.label_set("brax-overlap")
    assert entry["datasets"]["brax"]["root"] == "dataset" and entry["key"] == "image_id"
    assert entry["label_names"] == list(_brax_dataset.OVERLAP) and "Edema" not in entry["label_names"]
    assert m.label_set("brax-non-overlap")["label_names"] == _brax_dataset.NON_OVERLAP
    assert m.label_set("brax")["label_names"] == [*_brax_dataset.OVERLAP, *_brax_dataset.NON_OVERLAP]
    assert m.provenance["rules"]["labels"]["overlap_mapping"]["Pleural Other"] == "Pleural Other"
    cm = entry["label_names"].index("Cardiomegaly")

    for split in ("train", "val", "test"):
        for label_set in m.label_sets:
            common = dict(manifest=m, name="brax", dataset_path=brax_root, use_cache=False)
            ds = ManifestCXRDataset(**common, split=split, label_set=label_set)
            assert ((ds.labels == 1).sum(0) > 0).all()  # every label positive in every split
        # Cardiomegaly 1 / 0 / uncertain / not mentioned -> 1, 0, 0, 0
        ds = ManifestCXRDataset(**common, split=split, label_set="brax-overlap")
        for p, row in zip(ds._df["patient_id"], ds.labels):
            assert row[cm] == [1, 0, 0, 0][int(p[3:]) % 4]
    sub = ManifestCXRDataset(
        manifest=m,
        name="brax",
        dataset_path=brax_root,
        split="train",
        train_subset=32,
        label_set="brax-non-overlap",
        use_cache=False,
    )
    assert len(sub) == 32 and ((sub.labels == 1).sum(0) > 0).all()  # a held-out positive per label

    tool.verify(argparse.Namespace(manifest=str(out)), {"brax": brax_root})
    assert "OK, 599 images reproduced" in capsys.readouterr().out
    # other split fractions are another split
    monkeypatch.setattr(_brax_dataset, "SPLIT_FRACTIONS", {"train": 0.6, "val": 0.1, "test": 0.3})
    with pytest.raises(SystemExit):
        tool.verify(argparse.Namespace(manifest=str(out)), {"brax": brax_root})
    assert "re-derived data.csv differs" in capsys.readouterr().out


@pytest.mark.parametrize("m", [_brax_dataset, _vindr_dataset, _padchest_dataset], ids=lambda m: m.__name__)
def test_downstream_overlap_against_intersection10(m):
    # overlap labels map to SupProto MCRN's labels, the two sets are disjoint, and the split stratifies on both
    assert set(m.OVERLAP.values()) <= set(_chestxray14_dataset.CHEXBERT_FROM_NIH) and tool.OVERLAP_LABEL_SET == (
        "intersection10"
    )
    assert not set(m.OVERLAP) & set(m.NON_OVERLAP) and len(set(m.NON_OVERLAP)) == len(m.NON_OVERLAP)
    stratified = CHEXBERT_LABELS if m is _brax_dataset else m.STRATIFY_LABELS
    assert set(m.OVERLAP) | set(m.NON_OVERLAP) <= set(stratified)
    with pytest.raises(ValueError, match="not intersection10 labels"):
        tool.overlap_mapping({**m.OVERLAP, "x": "Fracture"})


def test_brax_subsets_must_nest(brax_root, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(tool, "PRETRAIN_MIN_SHORT_EDGE", 20)
    monkeypatch.setattr(_brax_dataset, "TRAIN_SUBSET_SIZES", (64, 32))
    real = _splits.nested_train_subsets

    def unnested(labels, strata, sizes, **kwargs):
        out = real(labels, strata, sizes, **kwargs)
        return {**out, 32: labels.index[~labels.index.isin(out[64])][:32]}

    monkeypatch.setattr(_splits, "nested_train_subsets", unnested)
    with pytest.raises(ValueError, match="don't nest"):
        tool.build(build_args(tmp_path / "m", "brax"), {"brax": brax_root})


def test_build_checks_label_coverage(toy_pretrain, tmp_path, monkeypatch):  # noqa: F811
    dataset_paths, export_dir = toy_pretrain
    real = tool.PretrainRecipe.derive

    def with_unlabelled_image(self, paths, root):
        derived = real(self, paths, root)
        extra = derived.table.iloc[:1].assign(image_id="i9", study_id="s9", patient_id="s9")
        return tool.Derived(pd.concat([derived.table, extra]), derived.label_sets, derived.rules)

    monkeypatch.setattr(tool.PretrainRecipe, "derive", with_unlabelled_image)
    with pytest.raises(ValueError, match="no labels for 1 toy images"):
        tool.build(build_args(tmp_path / "m", "pretrain", [["toy", export_dir]]), dataset_paths)
    assert not (tmp_path / "m").exists()


def test_provenance_is_json_stable(toy_pretrain, tmp_path):  # noqa: F811
    # verify compares re-derived values with the JSON ones: they must survive a round trip unchanged
    dataset_paths, export_dir = toy_pretrain
    out = tmp_path / "m"
    tool.build(build_args(out, "pretrain", [["toy", export_dir]]), dataset_paths)
    provenance = json.loads((out / "provenance.json").read_text())
    derived = tool.RECIPES["pretrain"].derive(dataset_paths, out)
    assert json.loads(json.dumps(derived.rules)) == provenance["rules"]
