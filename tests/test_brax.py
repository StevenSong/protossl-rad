import numpy as np
import pandas as pd
import pytest
from PIL import Image

from protossl_rad.datasets.cxr import CHEXBERT_LABELS, DOWNSTREAM_DATASETS, PRETRAIN_DATASETS, make_dataset
from protossl_rad.datasets.cxr._brax_dataset import METADATA_FILE, SPLIT_BUCKETS, patient_split
from protossl_rad.defines import UNKNOWN_LABEL

VIEWS = ["PA", "L", np.nan, "AP"]  # frontal, lateral, blank (other), frontal


@pytest.fixture
def brax_root(tmp_path):
    # the release's layout: master spreadsheet (unnamed index column) + images/<patient>/<study>/<series>/<image>.png.
    # 40 patients, one study each, 4 images per study; labels per study
    rows = []
    for p in range(40):
        patient = f"id_{p:04d}"
        for i, view in enumerate(VIEWS):
            rel = f"images/{patient}/Study_{p}/Series_{i}/image-{p}-{i}.png"
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((20, 24), p, dtype=np.uint8)).save(tmp_path / rel)
            labels = {label: np.nan for label in CHEXBERT_LABELS}
            labels["Cardiomegaly"] = [1.0, 0.0, -1.0, np.nan][p % 4]
            labels["No Finding"] = float(p % 2)
            rows.append(
                {
                    "DicomPath": rel.replace("images/", "Anonymized_DICOMs/").replace(".png", ".dcm"),
                    "PngPath": rel,
                    "PatientID": patient,
                    "AccessionNumber": 100 + p,
                    "ViewPosition": view,
                    **labels,
                }
            )
    pd.DataFrame(rows).to_csv(tmp_path / METADATA_FILE)
    return str(tmp_path)


def load(root, split, **kwargs):
    return make_dataset("brax", dataset_path=root, split=split, views=["frontal"], use_cache=False, **kwargs)


def test_brax_is_downstream_only():
    assert "brax" in DOWNSTREAM_DATASETS and "brax" not in PRETRAIN_DATASETS


def test_patient_split_is_a_fixed_hash():
    splits = [patient_split(f"id_{i}") for i in range(20000)]
    counts = pd.Series(splits).value_counts(normalize=True)
    expected = np.diff([0, *SPLIT_BUCKETS.values()]) / 100
    np.testing.assert_allclose(counts[list(SPLIT_BUCKETS)].to_numpy(), expected, atol=0.01)
    # the same id always lands in the same split
    assert [patient_split(f"id_{i}") for i in range(20)] == splits[:20]


def test_brax_frontal_images_labels_and_patient_split(brax_root):
    seen = {}
    for split in SPLIT_BUCKETS:
        ds = load(brax_root, split)
        df = ds._df
        assert set(df["view_raw"]) <= {"PA", "AP"}  # laterals and blank views dropped
        assert (df["split"] == split).all() and all(patient_split(p) == split for p in df["patient_id"])
        assert ds.label_names == CHEXBERT_LABELS and ds.labels.shape == (len(ds), 14)
        for p, row in zip(df["patient_id"], ds.labels):
            n = int(p.removeprefix("id_"))
            # 1 / 0 / uncertain / not mentioned -> 1, 0, UNKNOWN_LABEL, 0
            assert row[CHEXBERT_LABELS.index("Cardiomegaly")] == [1, 0, UNKNOWN_LABEL, 0][n % 4]
            assert row[CHEXBERT_LABELS.index("No Finding")] == n % 2
            assert row[CHEXBERT_LABELS.index("Edema")] == 0
        image = ds[0]["image"]
        assert image.mode == "RGB" and image.size == (24, 20)
        seen[split] = set(df["patient_id"])
    assert sum(map(len, seen.values())) == 40 and len(set.union(*seen.values())) == 40


def test_brax_label_subset(brax_root):
    ds = load(brax_root, "train", label_subset=["No Finding", "Cardiomegaly"])
    assert ds.label_names == ["No Finding", "Cardiomegaly"]
    assert ds.labels.tolist() == ds._df[["No Finding", "Cardiomegaly"]].to_numpy().tolist()
    with pytest.raises(ValueError, match="not in the current label set"):
        load(brax_root, "train", label_subset=["Nodule"])
