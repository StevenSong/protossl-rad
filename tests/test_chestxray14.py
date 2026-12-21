import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from test_brax import N_PATIENTS as N_BRAX_PATIENTS
from test_brax import brax_root  # noqa: F401 (fixture)
from test_report_labels import export, toy_pretrain  # noqa: F401 (fixtures)

from protossl_rad.datasets import file_sha256
from protossl_rad.datasets.cxr import (
    CHEXBERT_LABELS,
    DOWNSTREAM_DATASETS,
    PRETRAIN_DATASETS,
    ManifestCXRDataset,
    open_data_manifest,
)
from protossl_rad.datasets.cxr import _chestxray14_dataset
from protossl_rad.datasets.cxr._chestxray14_dataset import (
    CHEXBERT_FROM_NIH,
    FOUR_FINDINGS_DIR,
    FOUR_FINDINGS_FILES,
    FOUR_FINDINGS_LABELS,
    GOOGLE_LABELS,
    METADATA_FILE,
    NIH_LABELS,
    derive_google_four_findings_images,
    read_google_four_findings,
    read_nih_chexbert_labels,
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


def test_chestxray14_roles():
    # downstream for models pretrained without it, a pretraining source of recipe pretrain-nih
    assert "chestx-ray14" in DOWNSTREAM_DATASETS and "chestx-ray14" in PRETRAIN_DATASETS


def set_findings(nih_root, findings: dict[str, str]):
    # image file name -> its Finding Labels in the toy Data_Entry table (the rest stay No Finding)
    path = f"{nih_root}/{METADATA_FILE}"
    raw = pd.read_csv(path)
    for name, labels in findings.items():
        assert (raw["Image Index"] == name).sum() == 1
        raw.loc[raw["Image Index"] == name, "Finding Labels"] = labels
    raw.to_csv(path, index=False)


FINDINGS = {
    "00000001_000.png": "Mass|Effusion",
    "00000001_001.png": "Nodule|Mass",
    "00000002_000.png": "Fibrosis|Hernia",
    "00000003_002.png": "Infiltration",
}


def test_chexbert_from_nih():
    # CheXbert names in CheXbert's order, each from NIH labels, No Finding left out
    assert list(CHEXBERT_FROM_NIH) == [c for c in CHEXBERT_LABELS if c in CHEXBERT_FROM_NIH]
    assert len(CHEXBERT_FROM_NIH) == 10 and "No Finding" not in CHEXBERT_FROM_NIH
    assert {n for nih in CHEXBERT_FROM_NIH.values() for n in nih} <= set(NIH_LABELS)


def test_read_nih_chexbert_labels(nih_root):
    set_findings(nih_root, FINDINGS)
    labels = read_nih_chexbert_labels(f"{nih_root}/{METADATA_FILE}")
    assert list(labels.columns) == list(CHEXBERT_FROM_NIH) and len(labels) == 3 * N_PATIENTS
    assert labels.index[0] == "00000001_000" and set(np.unique(labels.to_numpy())) == {0.0, 1.0}
    positive = labels.apply(lambda r: list(r.index[r == 1]), axis=1)
    assert positive["00000001_000"] == ["Lung Lesion", "Pleural Effusion"]
    assert positive["00000001_001"] == ["Lung Lesion"]
    assert positive["00000002_000"] == ["Pleural Other"]  # Hernia has no CheXbert label
    assert positive["00000003_002"] == ["Lung Opacity"]
    assert int(labels.to_numpy().sum()) == 5
    set_findings(nih_root, {"00000004_000.png": "Effusion|Nodules"})
    with pytest.raises(ValueError, match="Finding Labels"):
        read_nih_chexbert_labels(f"{nih_root}/{METADATA_FILE}")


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


def args(out, recipe="google-four-findings", report_labels=None):
    return argparse.Namespace(out=str(out), recipe=recipe, report_labels=report_labels, allow_dirty=True)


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


def test_pretrain_nih_build_open_verify(toy_pretrain, nih_root, tmp_path, capsys, monkeypatch):  # noqa: F811
    monkeypatch.setattr(tool, "PRETRAIN_MIN_SHORT_EDGE", 20)
    set_findings(nih_root, FINDINGS)
    toy_paths, export_dir = toy_pretrain
    paths = {**toy_paths, "chestx-ray14": nih_root}
    report_labels = [["toy", export_dir]]
    with pytest.raises(SystemExit, match="takes pretraining datasets"):
        tool.build(args(tmp_path / "pretrain", "pretrain", report_labels), paths)
    with pytest.raises(SystemExit, match="takes --dataset chestx-ray14"):
        tool.build(args(tmp_path / "no-nih", "pretrain-nih", report_labels), toy_paths)
    with pytest.raises(SystemExit, match="--report-labels must name every --dataset with reports"):
        tool.build(args(tmp_path / "nih-labels", "pretrain-nih", [*report_labels, ["chestx-ray14", nih_root]]), paths)
    out = tmp_path / "data-manifests" / "toy-nih-v1"
    tool.build(args(out, "pretrain-nih", report_labels), paths)
    assert (out / "sources" / "toy").is_dir() and not (out / "sources" / "chestx-ray14").exists()

    m = open_data_manifest(str(out))
    assert m.role == "pretrain" and m.provenance["recipe"] == "pretrain-nih" and m.datasets == ["chestx-ray14", "toy"]
    # every NIH image in train, each its own study; the toy dataset's images as the pretrain recipe selects them
    nih = m.table[m.table["dataset"] == "chestx-ray14"]
    assert len(nih) == 3 * N_PATIENTS and (nih["split"] == "train").all() and nih["train_subset"].isna().all()
    assert nih["study_id"].equals(nih["image_id"]) and (nih[["width", "height"]] == [24, 20]).all(axis=None)
    assert list(m.table.loc[m.table["dataset"] == "toy", "image_id"]) == ["i0", "i1", "i3", "i4"]
    release = m.provenance["datasets"]["chestx-ray14"]["release_files"]
    assert release == {METADATA_FILE: file_sha256(f"{nih_root}/{METADATA_FILE}")}
    assert list(m.label_sets) == ["intersection10"]
    entry = m.label_set("intersection10")
    assert entry["label_names"] == list(CHEXBERT_FROM_NIH) and entry["encoding"] == "chexbert-uncertain-negative"
    assert entry["datasets"]["chestx-ray14"]["root"] == "dataset" and entry["datasets"]["toy"]["root"] == "manifest"

    # both datasets' targets under the same names: the toy export's CheXbert labels, NIH's mapped labels
    common = dict(manifest=m, split="train", label_set="intersection10", use_cache=False)
    toy = ManifestCXRDataset(**common, name="toy", dataset_path=toy_paths["toy"])
    ds = ManifestCXRDataset(**common, name="chestx-ray14", dataset_path=nih_root)
    cm, lesion = list(CHEXBERT_FROM_NIH).index("Cardiomegaly"), list(CHEXBERT_FROM_NIH).index("Lung Lesion")
    assert toy.labels.shape == (4, 10) and toy.labels[:2, cm].tolist() == [1, 1] and int(toy.labels.sum()) == 2
    assert ds.labels.shape == (3 * N_PATIENTS, 10) and int(ds.labels.sum()) == 5
    assert int(ds.labels[:, lesion].sum()) == 2
    counts = m.provenance["counts"]["labels"]["intersection10"]["chestx-ray14"]["train"]
    assert counts["Lung Lesion"] == {"positive": 2, "uncertain": 0, "unknown": 0}

    tool.verify(argparse.Namespace(manifest=str(out)), paths)
    assert f"OK, {3 * N_PATIENTS + 4} images reproduced" in capsys.readouterr().out


def test_pretrain_nih_brax_build_open_verify(
    toy_pretrain, nih_root, brax_root, tmp_path, capsys, monkeypatch  # noqa: F811
):
    monkeypatch.setattr(tool, "PRETRAIN_MIN_SHORT_EDGE", 20)
    toy_paths, export_dir = toy_pretrain
    paths = {**toy_paths, "chestx-ray14": nih_root, "brax": brax_root}
    report_labels = [["toy", export_dir]]
    with pytest.raises(SystemExit, match="takes --dataset chestx-ray14 besides"):
        tool.build(args(tmp_path / "nih-only", "pretrain-nih", report_labels), paths)
    with pytest.raises(SystemExit, match="takes --dataset chestx-ray14 and brax besides"):
        no_brax = {**toy_paths, "chestx-ray14": nih_root}
        tool.build(args(tmp_path / "no-brax", "pretrain-nih-brax", report_labels), no_brax)
    # one BRAX image a strip (long / short edge 6 > max_aspect_ratio): not a radiograph, left out
    strip = Path(brax_root, "images/id_0001/Study_1/Series_0/image-1-0.png")
    Image.fromarray(np.zeros((120, 20), dtype=np.uint8)).save(strip)
    out = tmp_path / "data-manifests" / "toy-nih-brax-v1"
    tool.build(args(out, "pretrain-nih-brax", report_labels), paths)

    m = open_data_manifest(str(out))
    assert m.provenance["recipe"] == "pretrain-nih-brax" and m.datasets == ["brax", "chestx-ray14", "toy"]
    # every BRAX image in train, every view; the toy dataset's lateral now kept too (the report filter still applies)
    brax = m.table[m.table["dataset"] == "brax"]
    assert len(brax) == 4 * N_BRAX_PATIENTS - 1 and brax["train_subset"].isna().all()
    assert (brax["split"] == "train").all()
    assert brax.groupby("view").size().to_dict() == {"frontal": 599, "lateral": 300, "other": 300}
    assert "image-1-0" not in set(brax["image_id"]) and m.provenance["rules"]["max_aspect_ratio"].startswith("5 ")
    assert list(m.table.loc[m.table["dataset"] == "toy", "image_id"]) == ["i0", "i1", "i2", "i3", "i4"]
    assert m.provenance["rules"]["views"]["kept"] == ["frontal", "lateral", "other"]
    spreadsheet = "master_spreadsheet_update.csv"
    assert m.provenance["datasets"]["brax"]["release_files"] == {spreadsheet: file_sha256(f"{brax_root}/{spreadsheet}")}
    entry = m.label_set("intersection10")
    assert sorted(entry["datasets"]) == ["brax", "chestx-ray14", "toy"] and entry["key"] == "study_id"
    assert entry["datasets"]["brax"]["reader"] == "brax-study-labels"

    # BRAX's targets: its study labels under intersection10, uncertain and not mentioned negative
    cm = list(CHEXBERT_FROM_NIH).index("Cardiomegaly")
    common = dict(manifest=m, split="train", label_set="intersection10", use_cache=False)
    ds = ManifestCXRDataset(**common, name="brax", dataset_path=brax_root)
    assert ds.labels.shape == (4 * N_BRAX_PATIENTS - 1, 10)
    assert int(ds.labels[:, cm].sum()) == 4 * N_BRAX_PATIENTS // 4  # Cardiomegaly 1 for every 4th patient (not 1)
    counts = m.provenance["counts"]["labels"]["intersection10"]["brax"]["train"]["Cardiomegaly"]
    assert counts == {"positive": 300, "uncertain": 300, "unknown": 0}

    tool.verify(argparse.Namespace(manifest=str(out)), paths)
    assert f"OK, {4 * N_BRAX_PATIENTS - 1 + 3 * N_PATIENTS + 5} images reproduced" in capsys.readouterr().out

    # pretrain-nih-brax-frontal: exactly the images tagged frontal of pretrain-nih-brax, same order and label set
    frontal = tmp_path / "data-manifests" / "toy-nih-brax-frontal-v1"
    tool.build(args(frontal, "pretrain-nih-brax-frontal", report_labels), paths)
    f = open_data_manifest(str(frontal))
    assert f.provenance["recipe"] == "pretrain-nih-brax-frontal" and f.datasets == m.datasets
    expected = m.table[m.table["view"] == "frontal"].reset_index(drop=True)
    pd.testing.assert_frame_equal(f.table.reset_index(drop=True), expected)
    assert len(f.table[f.table["dataset"] == "brax"]) == 599 and "i2" not in set(f.table["image_id"])
    assert f.provenance["rules"]["views"]["kept"] == ["frontal"]
    assert f.label_sets == m.label_sets
    tool.verify(argparse.Namespace(manifest=str(frontal)), paths)
    assert f"OK, {len(expected)} images reproduced" in capsys.readouterr().out


def test_cache_tools_on_a_manifest(toy_pretrain, nih_root, tmp_path, capsys, monkeypatch):  # noqa: F811
    # chestx-ray14 has no source dataset class: its images are cached and checked from the manifest's rows
    from protossl_rad.datasets import _image_cache
    from protossl_rad.tools import cache_cxr_images, check_cxr_cache

    monkeypatch.setattr(tool, "PRETRAIN_MIN_SHORT_EDGE", 20)
    monkeypatch.setattr(_image_cache, "CACHE_DIR", str(tmp_path / "cache"))
    toy_paths, export_dir = toy_pretrain
    out = tmp_path / "data-manifests" / "toy-nih-v1"
    tool.build(args(out, "pretrain-nih", [["toy", export_dir]]), {**toy_paths, "chestx-ray14": nih_root})
    common = ["--data-manifest", str(out), "--dataset", "chestx-ray14", nih_root]
    check = [*common, "--sample", "5", "--num-workers", "1"]
    with pytest.raises(SystemExit):
        check_cxr_cache.main(check)
    assert "missing: 600" in capsys.readouterr().out
    cache_cxr_images.main(common)
    assert f"chestx-ray14 train: {3 * N_PATIENTS} images cached" in capsys.readouterr().out  # no val / test
    check_cxr_cache.main(check)
    assert "all OK" in capsys.readouterr().out
    # a run on the manifest finds the cache without building it
    m = open_data_manifest(str(out))
    ds = ManifestCXRDataset(manifest=m, name="chestx-ray14", dataset_path=nih_root, split="train")
    assert ds[0]["image"].size == (24, 20)
    (Path(_image_cache.get_cache_root("chestx-ray14")) / "images" / "00000001_000.png").unlink()
    with pytest.raises(SystemExit):
        check_cxr_cache.main(check)
    with pytest.raises(SystemExit):  # brax isn't in the manifest
        cache_cxr_images.main(["--data-manifest", str(out), "--dataset", "brax", nih_root])
