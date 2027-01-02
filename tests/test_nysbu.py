import argparse

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pydicom = pytest.importorskip("pydicom")
from test_midrc import write_dicom  # noqa: E402

from protossl_rad.datasets.cxr import DOWNSTREAM_DATASETS, ManifestCXRDataset, open_data_manifest  # noqa: E402
from protossl_rad.datasets.cxr import _downstream_rules, _nysbu_dataset  # noqa: E402
from protossl_rad.datasets.cxr._cxr_image_io import image_reader, read_dicom_image  # noqa: E402
from protossl_rad.datasets.cxr._nysbu_dataset import (  # noqa: E402
    CLINICAL_FILE,
    COMORBIDITIES,
    LABELS,
    PATIENT_COLUMN,
    SPLIT_FRACTIONS,
    derive_nysbu_images,
    read_nysbu_comorbidities,
    read_nysbu_images,
)
from protossl_rad.tools import build_data_manifest as tool  # noqa: E402

N_PATIENTS = 300


@pytest.fixture
def nysbu_root(tmp_path, monkeypatch):
    # clinical/ and images/<patient>/<study>/<series>/<file>.dcm: per patient 2 studies of a standard image and its
    # line-enhanced copy (same acquisition time, created later, the lower image id); patient 0 also has one image of
    # every kind that is left out, patient 1 an unknown comorbidity, patient 2 is a minor
    monkeypatch.setattr(_nysbu_dataset, "TRAIN_SUBSET_SIZES", (96, 48))
    monkeypatch.setattr(_downstream_rules, "MAX_CI_HALF_WIDTH", 0.2)
    rng = np.random.default_rng(0)
    left_out = [{"ViewPosition": "LATERAL"}, {"BodyPartExamined": "PORT ABDOMEN"}, {"Modality": "CT"}]
    rows = []
    for p in range(N_PATIENTS):
        images = [(s, e, {}) for s in range(2) for e in range(2)]
        images += [(0, 2 + i, t) for i, t in enumerate(left_out)] if p == 0 else []
        for s, e, kind in images:
            day = f"190101{2 - s:02d}"  # the second study is the first in time
            uid = f"1.3.{p}.{s}.{9 - e}"
            tags = {"Modality": "DX", "BodyPartExamined": "CHEST", "ViewPosition": "AP", "StudyDescription": "CHEST AP"}
            tags |= {"PatientID": f"A{p}", "PatientAge": "012Y" if p == 2 else f"{20 + p % 70:03d}Y"}
            tags |= {"PatientSex": "MF"[p % 2], "StudyInstanceUID": f"1.1.{p}.{s}", "SOPInstanceUID": uid}
            tags |= {"StudyDate": day, "StudyTime": "120000", "AcquisitionDate": day, "AcquisitionTime": "120100.5"}
            tags |= {"ContentDate": day, "ContentTime": f"12010{1 + e}", **kind}
            path = tmp_path / "images" / f"A{p}" / f"1.1.{p}.{s}" / f"1.2.{p}.{s}.{e}" / f"{uid}.dcm"
            write_dicom(path, np.full((20, 24), 100 + p), (200, 400), **tags)
        share = {name: 0.4 if name in LABELS else 0.03 for name in COMORBIDITIES}
        row = {c: "Yes" if rng.random() < share[name] else "No" for name, c in COMORBIDITIES.items()}
        row["hf_ef_v"] = {"Yes": "HFpEF"}.get(row["hf_ef_v"], "No")
        rows.append({PATIENT_COLUMN: f"A{p}", **row} | ({"copd_v": "NA"} if p == 1 else {}))
    (tmp_path / "clinical").mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / CLINICAL_FILE)
    return str(tmp_path)


def test_nysbu_constants():
    assert "covid-19-ny-sbu" in DOWNSTREAM_DATASETS and image_reader("covid-19-ny-sbu") is read_dicom_image
    assert set(LABELS) < set(COMORBIDITIES)


def test_read_nysbu_comorbidities(nysbu_root):
    labels = read_nysbu_comorbidities(f"{nysbu_root}/{CLINICAL_FILE}")
    raw = pd.read_parquet(f"{nysbu_root}/{CLINICAL_FILE}").set_index(PATIENT_COLUMN)
    assert list(labels.columns) == list(COMORBIDITIES) and labels.index.name == "patient_id"
    assert (labels["Heart failure"] == (raw["hf_ef_v"] == "HFpEF")).all() and (raw["hf_ef_v"] == "HFpEF").any()
    assert labels.isna().sum().sum() == 1 and np.isnan(labels.loc["A1", "COPD"])
    raw.assign(htn_v="maybe").reset_index().to_parquet(f"{nysbu_root}/{CLINICAL_FILE}")
    with pytest.raises(ValueError, match="maybe"):
        read_nysbu_comorbidities(f"{nysbu_root}/{CLINICAL_FILE}")


def test_read_nysbu_images(nysbu_root):
    images = read_nysbu_images(nysbu_root).set_index("image_id")
    reasons = [images["excluded"][f"1.3.0.0.{i}"] for i in (7, 6, 5)]
    assert reasons == ["not frontal", "not a chest image", "not CR or DX"]
    excluded = images.groupby("patient_id")["excluded"].agg(set)
    assert excluded["A1"] == {"a comorbidity of the patient isn't known"} and excluded["A2"] == {"under 18"}
    assert (excluded.drop(["A0", "A1", "A2"]) == {""}).all()


def test_derive_nysbu_images(nysbu_root, monkeypatch):
    images, left_out = derive_nysbu_images(nysbu_root, min_short_edge=20)
    assert sum(left_out.values()) == 3 + 4 + 4 and images["patient_id"].nunique() == N_PATIENTS - 2
    share = images.drop_duplicates("patient_id")["split"].value_counts(normalize=True)
    assert all(abs(share[split] - f) < 0.05 for split, f in SPLIT_FRACTIONS.items())
    # never the enhanced copies: both studies in train, the earlier one elsewhere
    assert images["image_id"].str.endswith(".9").all()
    train = images["split"] == "train"
    assert (images[train].groupby("patient_id").size() == 2).all()
    assert images.loc[~train, "patient_id"].is_unique and images.loc[~train, "study_id"].str.endswith(".1").all()
    for size in (96, 48):
        assert (images["train_subset"] <= size).fillna(False).sum() == size
    monkeypatch.setattr(_nysbu_dataset, "LABELS", LABELS[1:])
    with pytest.raises(ValueError, match="differ from the set: \\['Hypertension'\\]"):
        derive_nysbu_images(nysbu_root, min_short_edge=20)


def test_nysbu_build_open_verify(nysbu_root, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tool, "PRETRAIN_MIN_SHORT_EDGE", 20)
    out = tmp_path / "data-manifests" / "covid-19-ny-sbu-v1"
    paths = {"covid-19-ny-sbu": nysbu_root}
    tool.build(argparse.Namespace(out=str(out), recipe="covid-19-ny-sbu", report_labels=None, allow_dirty=True), paths)
    m = open_data_manifest(str(out))
    assert m.label_set("covid-19-ny-sbu")["label_names"] == LABELS
    raw = read_nysbu_comorbidities(f"{nysbu_root}/{CLINICAL_FILE}")
    for split in ("train", "val", "test"):
        common = dict(manifest=m, name="covid-19-ny-sbu", dataset_path=nysbu_root, use_cache=False)
        ds = ManifestCXRDataset(**common, split=split, label_set="covid-19-ny-sbu")
        rows = m.table[m.table["split"] == split].sort_values("image_id")
        assert (ds.labels.numpy() == raw.loc[rows["patient_id"], LABELS].to_numpy()).all()
    assert ds[0]["image"].size == (24, 20)
    tool.verify(argparse.Namespace(manifest=str(out)), paths)
    assert f"OK, {len(m.table)} images reproduced" in capsys.readouterr().out
