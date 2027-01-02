import argparse
import json

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom")
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.pixels import get_decoder  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, JPEGLosslessSV1  # noqa: E402

from protossl_rad.datasets.cxr import DOWNSTREAM_DATASETS, ManifestCXRDataset, open_data_manifest  # noqa: E402
from protossl_rad.datasets.cxr import _cxr_image_io, _downstream_rules, _midrc_dataset  # noqa: E402
from protossl_rad.datasets.cxr._cxr_image_io import image_reader, read_dicom_image, read_midrc_image  # noqa: E402
from protossl_rad.datasets.cxr._midrc_dataset import (  # noqa: E402
    CASES_FILE,
    CONDITIONS,
    EXCLUDED_CONDITIONS,
    MANIFEST_FILE,
    SPLIT_FRACTIONS,
    UNKNOWN_AGE,
    derive_midrc_images,
    read_midrc_conditions,
    read_midrc_images,
)
from protossl_rad.datasets.cxr._midrc_image_lists import CORRUPT_IMAGES, INVERTED_IMAGES, LATERAL_IMAGES  # noqa: E402
from protossl_rad.tools import build_data_manifest as tool  # noqa: E402

N_CASES = 300


def write_dicom(path, pixels, window=None, lut=None, **tags):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.1"
    meta.MediaStorageSOPInstanceUID = path.stem
    ds = Dataset()
    ds.file_meta = meta
    ds.Rows, ds.Columns = pixels.shape[:2]
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    if window is not None:
        ds.WindowCenter, ds.WindowWidth = window
    if lut is not None:
        item = Dataset()
        item.add_new("LUTDescriptor", "US", [len(lut), 0, 16])
        item.add_new("LUTData", "US", list(lut))
        ds.VOILUTSequence = [item]
    for name, value in tags.items():
        setattr(ds, name, value)
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)


def test_midrc_constants():
    assert "midrc-sccm-virus" in DOWNSTREAM_DATASETS and image_reader("midrc-sccm-virus") is read_midrc_image
    assert len(INVERTED_IMAGES) == 38 and len(LATERAL_IMAGES) == 6 and not INVERTED_IMAGES & LATERAL_IMAGES
    assert len(CORRUPT_IMAGES) == 1
    assert len(set(CONDITIONS)) == len(CONDITIONS) == 14 and not set(CONDITIONS) & set(EXCLUDED_CONDITIONS)
    assert get_decoder(JPEGLosslessSV1).is_available  # the release's transfer syntax, in the dicom extra


def test_read_midrc_image(tmp_path, monkeypatch):
    ramp = np.array([[0, 1, 2, 3]] * 2)
    lut = (0, 100, 400, 1000)
    write_dicom(tmp_path / "1.1.dcm", ramp, lut=lut)
    with pytest.raises(ValueError, match="VOILUTSequence"):
        read_dicom_image(str(tmp_path / "1.1.dcm"))
    # no window: the LUT, then min-max
    assert np.asarray(read_midrc_image(str(tmp_path / "1.1.dcm")))[0].tolist() == [0, 26, 102, 255]
    # a window goes first
    write_dicom(tmp_path / "1.2.dcm", ramp, lut=lut, window=(2, 4))
    expected = np.asarray(read_midrc_image(str(tmp_path / "1.2.dcm")))
    write_dicom(tmp_path / "1.3.dcm", ramp, window=(2, 4))
    assert (expected == np.asarray(read_dicom_image(str(tmp_path / "1.3.dcm")))).all()
    # listed as inverted
    monkeypatch.setattr(_cxr_image_io, "INVERTED_IMAGES", frozenset(["1.2"]))
    assert (np.asarray(read_midrc_image(str(tmp_path / "1.2.dcm"))) == 255 - expected).all()
    assert (np.asarray(read_midrc_image(str(tmp_path / "1.3.dcm"))) == expected).all()


@pytest.fixture
def midrc_root(tmp_path, monkeypatch):
    # clinical/ (the case table) and images/<case>/<study>/<series>/<image>.dcm: per case a tagged or untagged frontal;
    # the first cases also have one image of every kind that is left out
    monkeypatch.setattr(_downstream_rules, "MAX_CI_HALF_WIDTH", 0.2)
    monkeypatch.setattr(_midrc_dataset, "TRAIN_SUBSET_SIZES", (96, 48))
    monkeypatch.setattr(_midrc_dataset, "LATERAL_IMAGES", frozenset(["1.3.0.16"]))
    monkeypatch.setattr(_midrc_dataset, "CORRUPT_IMAGES", frozenset(["1.3.0.18"]))
    rng = np.random.default_rng(0)
    left_out = [
        {"ViewPosition": "LL"},
        {"SeriesDescription": "W Chest Lat"},
        {"StudyDescription": "CHEST 2 VIEWS"},
        {"ViewPosition": "AP", "BodyPartExamined": "ABDOMEN"},
        {"ViewPosition": "PA", "ImageType": ["DERIVED", "SECONDARY", ""]},
        {"ViewPosition": "AP", "BitsAllocated": 8},
        {"ViewPosition": "PA"},  # 1.3.0.16, listed as lateral
        {"ViewPosition": "AP", "Modality": "CT"},
        {"ViewPosition": "AP"},  # 1.3.0.18, listed as corrupt
    ]
    cases = []
    for c in range(N_CASES):
        case = f"case-{c}"
        kinds = [{"ViewPosition": ["AP", "", "CHEST AP PORT X-"][c % 3], "StudyDescription": "DX CHEST 1 VIEW"}]
        kinds += left_out if c == 0 else []
        for i, kind in enumerate(kinds):
            uid = f"1.3.{c}.{i if i == 0 else 9 + i}"
            tags = {"Modality": "DX", "BodyPartExamined": "CHEST", "PatientAge": f"{20 + c % 70:03d}Y", **kind}
            tags |= {"PatientID": case, "StudyInstanceUID": f"1.1.{c}", "SOPInstanceUID": uid}
            tags |= {"StudyDate": "19600101", "StudyTime": "120000"}
            tags |= {"PatientAge": ""} if c in (3, 4) else {}
            pixels = np.full((20, 24), 100 + c)
            write_dicom(
                tmp_path / "images" / case / f"1.1.{c}" / f"1.2.{c}.{i}" / f"{uid}.dcm", pixels, (200, 400), **tags
            )
        listed = [n for n in [*CONDITIONS, "COVID-19"] if rng.random() < 0.3] + ["Rare"] * (c % 50 == 7)
        listed += listed[:1]  # the portal repeats some
        age = {1: 12, 2: None, 3: None, 4: 50}.get(c, 20 + c % 70)
        conditions = [{"condition_name": n} for n in listed] or None
        cases.append(
            {"submitter_id": case, "sex": ["Male", "Female"][c % 2], "age_at_index": age, "conditions": conditions}
        )
    (tmp_path / "clinical").mkdir()
    (tmp_path / CASES_FILE).write_text(json.dumps(cases))
    (tmp_path / MANIFEST_FILE).write_text("[]")
    return str(tmp_path)


def test_read_midrc_conditions(midrc_root):
    labels = read_midrc_conditions(f"{midrc_root}/{CASES_FILE}")
    cases = json.loads(open(f"{midrc_root}/{CASES_FILE}").read())
    assert len(labels) == N_CASES and labels.index.name == "patient_id" and set(np.unique(labels)) == {0, 1}
    for case in cases:
        listed = {c["condition_name"] for c in case["conditions"] or []}
        assert set(labels.columns[labels.loc[case["submitter_id"]] == 1]) == listed


def test_read_midrc_images(midrc_root):
    images = read_midrc_images(midrc_root).set_index("image_id")
    assert images.loc[[f"1.3.0.{i}" for i in range(10, 19)], "excluded"].tolist() == [
        "not frontal",
        "not frontal",
        "not frontal",
        "not a chest image",
        "dual-energy bone or soft-tissue image",
        "screenshot (color or 8-bit)",
        "not frontal",
        "not CR or DX",
        "corrupt pixels",
    ]
    # the case table's age, else the DICOM's, else UNKNOWN_AGE
    age = images["age"]
    assert [age[f"1.3.{c}.0"] for c in (0, 1, 2, 3, 4)] == [20, 12, 22, UNKNOWN_AGE, 50]
    assert images["excluded"]["1.3.1.0"] == "under 18"
    kept = images[images["excluded"] == ""]
    assert len(kept) == N_CASES - 1 and set(kept["view"]) == {"frontal"} and set(kept["view_raw"]) >= {"", "AP"}


def test_derive_midrc_images(midrc_root, monkeypatch):
    images, left_out = derive_midrc_images(midrc_root, min_short_edge=20)
    assert len(images) == N_CASES - 1 and sum(left_out.values()) == 10 and left_out["under 18"] == 1
    share = images["split"].value_counts(normalize=True)
    assert all(abs(share[split] - f) < 0.05 for split, f in SPLIT_FRACTIONS.items())
    labels = read_midrc_conditions(f"{midrc_root}/{CASES_FILE}").loc[images["patient_id"], CONDITIONS]
    labels = labels.set_axis(images.index)
    for size in (96, 48):
        subset = images.index[(images["train_subset"] <= size).fillna(False).astype(bool)]
        assert len(subset) == size and (labels.loc[subset].sum() > 0).all()
    # the label set must be what the cutoff gives
    monkeypatch.setattr(_downstream_rules, "MAX_CI_HALF_WIDTH", 1)
    with pytest.raises(ValueError, match="'Rare'"):
        derive_midrc_images(midrc_root, min_short_edge=20)


def test_midrc_build_open_verify(midrc_root, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tool, "PRETRAIN_MIN_SHORT_EDGE", 20)
    out = tmp_path / "data-manifests" / "midrc-sccm-virus-v1"
    paths = {"midrc-sccm-virus": midrc_root}
    tool.build(argparse.Namespace(out=str(out), recipe="midrc-sccm-virus", report_labels=None, allow_dirty=True), paths)
    m = open_data_manifest(str(out))
    entry = m.label_set("midrc-sccm-virus")
    assert entry["label_names"] == CONDITIONS and entry["key"] == "patient_id"
    raw = read_midrc_conditions(f"{midrc_root}/{CASES_FILE}")
    for split in ("train", "val", "test"):
        common = dict(manifest=m, name="midrc-sccm-virus", dataset_path=midrc_root, use_cache=False)
        ds = ManifestCXRDataset(**common, split=split, label_set="midrc-sccm-virus")
        assert ((ds.labels == 1).sum(0) > 0).all() and set(ds.labels.unique().tolist()) == {0, 1}
        rows = m.table[m.table["split"] == split].sort_values("image_id")
        assert (ds.labels.numpy() == raw.loc[rows["patient_id"], CONDITIONS].to_numpy()).all()
    assert ds[0]["image"].size == (24, 20)  # decoded by the MIDRC reader
    tool.verify(argparse.Namespace(manifest=str(out)), paths)
    assert f"OK, {N_CASES - 1} images reproduced" in capsys.readouterr().out
