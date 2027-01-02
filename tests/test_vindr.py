import argparse

import numpy as np
import pandas as pd
import pytest

pydicom = pytest.importorskip("pydicom")
from pydicom.dataset import Dataset, FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid  # noqa: E402

from protossl_rad.datasets.cxr import DOWNSTREAM_DATASETS, ManifestCXRDataset, open_data_manifest  # noqa: E402
from protossl_rad.datasets.cxr import _downstream_rules, _vindr_dataset  # noqa: E402
from protossl_rad.datasets.cxr._cxr_image_io import image_reader, read_dicom_image  # noqa: E402
from protossl_rad.datasets.cxr._vindr_dataset import (  # noqa: E402
    LABEL_FILES,
    LABELS_DIR,
    NON_OVERLAP,
    OVERLAP,
    STRATIFY_LABELS,
    derive_vindr_images,
    read_vindr_labels,
)
from protossl_rad.tools import build_data_manifest as tool  # noqa: E402

LABELS = STRATIFY_LABELS + ["Other lesion"]
RARE = ["Pneumothorax", "Mediastinal shift", "Rib fracture"]  # too rare in test for the label sets
N_TRAIN, N_TEST = 200, 60


def write_dicom(path, pixels, photometric="MONOCHROME2", window=None, rescale=None):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = Dataset()
    ds.file_meta = meta
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    if window is not None:
        ds.WindowCenter, ds.WindowWidth = window
    if rescale is not None:
        ds.RescaleSlope, ds.RescaleIntercept = rescale
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)


def test_read_dicom_image(tmp_path):
    ramp = np.array([[0, 100, 200, 300, 4095]] * 4)
    write_dicom(tmp_path / "w.dicom", ramp, window=(200.5, 201))  # linear window [100, 300]
    assert np.asarray(read_dicom_image(str(tmp_path / "w.dicom")))[0].tolist() == [0, 0, 128, 255, 255]
    write_dicom(tmp_path / "r.dicom", ramp, window=(400.5, 201), rescale=(2, 0))  # in rescaled units
    assert np.asarray(read_dicom_image(str(tmp_path / "r.dicom")))[0].tolist() == [0, 0, 128, 255, 255]
    write_dicom(tmp_path / "m1.dicom", ramp, photometric="MONOCHROME1", window=(200.5, 201))
    assert np.asarray(read_dicom_image(str(tmp_path / "m1.dicom")))[0].tolist() == [255, 255, 128, 0, 0]
    write_dicom(tmp_path / "n.dicom", np.array([[100, 300, 500]] * 2))  # no window: min-max
    im = read_dicom_image(str(tmp_path / "n.dicom"))
    assert im.mode == "L" and np.asarray(im)[0].tolist() == [0, 128, 255]
    assert image_reader("vindr-cxr") is read_dicom_image


@pytest.fixture
def vindr_root(tmp_path):
    # the release's layout: annotations/ (train: 3 reader rows per image, test: one consensus row) and
    # {train,test}/<image_id>.dicom. every label has positives in train (by majority) and test
    rng = np.random.default_rng(0)
    root = tmp_path / "vindr-cxr"
    rows = {"train": [], "test": []}
    for split, n in (("train", N_TRAIN), ("test", N_TEST)):
        for i in range(n):
            image_id = f"{split[:2]}{i:04d}"
            write_dicom(root / split / f"{image_id}.dicom", np.full((20, 24), i), window=(50, 100))
            truth = {label: int(rng.random() < 0.35) for label in LABELS}
            truth |= {label: int(i % 20 == 0) for label in RARE}
            if split == "test":
                rows[split].append({"image_id": image_id, **truth})
                continue
            # 2 readers agree on the truth, the third flips every label
            for r in range(3):
                values = {k: v if r < 2 else 1 - v for k, v in truth.items()}
                rows[split].append({"image_id": image_id, "rad_id": f"R{(i + r) % 17}", **values})
    (root / LABELS_DIR).mkdir()
    for split, rel in LABEL_FILES.items():
        pd.DataFrame(rows[split]).to_csv(root / LABELS_DIR / rel, index=False)
    return str(root)


@pytest.fixture(autouse=True)
def toy_subset_sizes(monkeypatch):
    # the toy train split has 160 images, up to 19 of them held out (one positive per label)
    monkeypatch.setattr(_vindr_dataset, "TRAIN_SUBSET_SIZES", (96, 48))
    monkeypatch.setattr(_downstream_rules, "MAX_CI_HALF_WIDTH", 0.25)


def test_vindr_is_downstream_only():
    assert "vindr-cxr" in DOWNSTREAM_DATASETS


def test_read_vindr_labels(vindr_root):
    labels = read_vindr_labels(f"{vindr_root}/{LABELS_DIR}")
    assert len(labels) == N_TRAIN + N_TEST and set(LABELS) <= set(labels.columns)
    # the majority (2 of 3) is the truth the first two readers gave, not the flipped third
    train = pd.read_csv(f"{vindr_root}/{LABELS_DIR}/{LABEL_FILES['train']}")
    first = train.groupby("image_id").first()[LABELS]
    assert (labels.loc[first.index, LABELS] == first).all(axis=None)
    path = f"{vindr_root}/{LABELS_DIR}/{LABEL_FILES['train']}"
    train.iloc[1:].to_csv(path, index=False)
    with pytest.raises(ValueError, match="3 readers per image"):
        read_vindr_labels(f"{vindr_root}/{LABELS_DIR}")


def test_derive_vindr_images(vindr_root, monkeypatch):
    monkeypatch.setattr(_vindr_dataset, "TRAIN_VAL_FRACTIONS", {"train": 0.8, "val": 0.2})
    images = derive_vindr_images(vindr_root, min_short_edge=20)
    assert len(images) == N_TRAIN + N_TEST and (images[["width", "height"]] == [24, 20]).all(axis=None)
    assert (images["split"] == "test").equals(images["image_id"].str.startswith("te"))
    assert images["patient_id"].equals(images["image_id"]) and set(images["view"]) == {"frontal"}
    assert abs((images["split"] == "val").sum() / N_TRAIN - 0.2) < 0.05
    official = images["image_id"].str[:2].map({"tr": "train", "te": "test"})
    assert images["rel_path"].equals(official + "/" + images["image_id"] + ".dicom")
    # nested subsets of the training images, every split class positive in each
    labels = read_vindr_labels(f"{vindr_root}/{LABELS_DIR}").loc[images["image_id"], STRATIFY_LABELS]
    labels = labels.set_axis(images.index)
    assert images.loc[images["split"] != "train", "train_subset"].isna().all()
    previous = set(images.index[images["split"] == "train"])
    for size in (96, 48):
        subset = set(images.index[(images["train_subset"] <= size).fillna(False).astype(bool)])
        assert len(subset) == size and subset <= previous and (labels.loc[list(subset)].sum() > 0).all()
        previous = subset


def test_vindr_build_open_verify(vindr_root, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(tool, "PRETRAIN_MIN_SHORT_EDGE", 20)
    monkeypatch.setattr(_vindr_dataset, "TRAIN_VAL_FRACTIONS", {"train": 0.8, "val": 0.2})
    out = tmp_path / "data-manifests" / "vindr-v1"
    paths = {"vindr-cxr": vindr_root}
    tool.build(argparse.Namespace(out=str(out), recipe="vindr", report_labels=None, allow_dirty=True), paths)
    m = open_data_manifest(str(out))
    assert sorted(m.label_sets) == ["vindr", "vindr-non-overlap", "vindr-overlap"]
    assert m.label_set("vindr-overlap")["label_names"] == list(OVERLAP)
    assert m.label_set("vindr-non-overlap")["label_names"] == NON_OVERLAP and "No finding" not in OVERLAP
    assert m.label_set("vindr")["label_names"] == [*OVERLAP, *NON_OVERLAP]
    for split in ("train", "val", "test"):
        for label_set in m.label_sets:
            ds = ManifestCXRDataset(
                manifest=m, name="vindr-cxr", dataset_path=vindr_root, split=split, label_set=label_set, use_cache=False
            )
            assert ((ds.labels == 1).sum(0) > 0).all() and set(ds.labels.unique().tolist()) == {0, 1}
    assert ds[0]["image"].size == (24, 20)  # decoded by the DICOM reader
    tool.verify(argparse.Namespace(manifest=str(out)), paths)
    assert f"OK, {N_TRAIN + N_TEST} images reproduced" in capsys.readouterr().out
