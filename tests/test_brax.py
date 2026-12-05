import numpy as np
import pandas as pd
import pytest
from PIL import Image

from protossl_rad.datasets.cxr import CHEXBERT_LABELS, DOWNSTREAM_DATASETS, PRETRAIN_DATASETS, make_dataset
from protossl_rad.datasets.cxr import _brax_dataset
from protossl_rad.datasets.cxr._brax_dataset import METADATA_FILE, SPLIT_FRACTIONS, get_brax_metadata, train_subsets
from protossl_rad.datasets.cxr._splits import age_bin, nested_train_subsets, stratify_groups
from protossl_rad.defines import UNKNOWN_LABEL

N_PATIENTS = 300
VIEWS = ["PA", "L", np.nan, "AP"]  # frontal, lateral, blank (other), frontal


@pytest.fixture
def brax_root(tmp_path):
    # the release's layout: master spreadsheet (unnamed index column) + images/<patient>/<study>/<series>/<image>.png.
    # one study per patient, 4 images, labels per study: every label positive for >= 10 patients, Cardiomegaly cycling
    # through 1 / 0 / uncertain / not mentioned
    rng = np.random.default_rng(0)
    rows = []
    for p in range(N_PATIENTS):
        patient = f"id_{p:04d}"
        labels = {label: rng.choice([1.0, 0.0, np.nan], p=[0.1, 0.3, 0.6]) for label in CHEXBERT_LABELS}
        labels["Cardiomegaly"] = [1.0, 0.0, -1.0, np.nan][p % 4]
        age = "85 or more" if p % 7 == 0 else str(rng.integers(0, 85))
        for i, view in enumerate(VIEWS):
            rel = f"images/{patient}/Study_{p}/Series_{i}/image-{p}-{i}.png"
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((20, 24), p % 256, dtype=np.uint8)).save(tmp_path / rel)
            rows.append(
                {
                    "DicomPath": rel.replace("images/", "Anonymized_DICOMs/").replace(".png", ".dcm"),
                    "PngPath": rel,
                    "PatientID": patient,
                    "PatientSex": "MF"[p % 2],
                    "PatientAge": age,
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


def test_brax_frontal_images_labels_and_patient_split(brax_root):
    seen = {}
    for split in SPLIT_FRACTIONS:
        ds = load(brax_root, split)
        df = ds._df
        assert set(df["view_raw"]) <= {"PA", "AP"}  # laterals and blank views dropped
        assert (df["split"] == split).all()
        assert ds.label_names == CHEXBERT_LABELS and ds.labels.shape == (len(ds), 14)
        assert ((ds.labels == 1).sum(0) > 0).all()  # every label in every split
        for p, row in zip(df["patient_id"], ds.labels):
            # 1 / 0 / uncertain / not mentioned -> 1, 0, UNKNOWN_LABEL, 0
            assert row[CHEXBERT_LABELS.index("Cardiomegaly")] == [1, 0, UNKNOWN_LABEL, 0][int(p[3:]) % 4]
        image = ds[0]["image"]
        assert image.mode == "RGB" and image.size == (24, 20)
        seen[split] = set(df["patient_id"])
        assert abs(len(seen[split]) / N_PATIENTS - SPLIT_FRACTIONS[split]) < 0.05
    assert sum(map(len, seen.values())) == N_PATIENTS and len(set.union(*seen.values())) == N_PATIENTS
    df = get_brax_metadata(brax_root)
    assert df.loc[df["patient_id"] == "id_0000", "age"].tolist() == [85] * 4  # "85 or more"


def test_brax_label_subset(brax_root):
    ds = load(brax_root, "train", label_subset=["No Finding", "Cardiomegaly"])
    assert ds.label_names == ["No Finding", "Cardiomegaly"]
    assert ds.labels.tolist() == ds._df[["No Finding", "Cardiomegaly"]].to_numpy().tolist()
    with pytest.raises(ValueError, match="not in the current label set"):
        load(brax_root, "train", label_subset=["Nodule"])


def test_brax_train_subsets(brax_root, monkeypatch):
    monkeypatch.setattr(_brax_dataset, "TRAIN_SUBSET_SIZES", (64, 32))
    full = load(brax_root, "train")
    subsets = train_subsets(get_brax_metadata(brax_root))
    assert set(subsets[32]) <= set(subsets[64]) <= set(full._df["image_id"])
    ds = load(brax_root, "train", train_subset=32, label_subset=["Edema"])
    assert sorted(ds._df["image_id"]) == sorted(subsets[32]) and len(ds) == 32
    # same ids as in the whole split, the subset only selects
    whole = full._df.set_index("image_id")["sample_id"]
    assert ds.sample_ids.tolist() == whole.loc[ds._df["image_id"]].tolist()
    assert (ds.labels == 1).any()
    with pytest.raises(ValueError, match="must be one of"):
        load(brax_root, "train", train_subset=48)
    with pytest.raises(ValueError, match="frontal train split"):
        load(brax_root, "test", train_subset=32)


def test_age_bins_as_protossl():
    assert age_bin(pd.Series([0, 1, 20, 21, 80, 85])).tolist() == [-1, 0, 0, 1, 3, 4]


def test_stratify_groups():
    rng = np.random.default_rng(0)
    n = 3000
    membership = rng.random((n, 6)) < np.array([0.003, 0.01, 0.05, 0.2, 0.5, 1.0])
    sizes = rng.integers(1, 4, n)
    fractions = {"train": 0.5, "val": 0.1, "test": 0.4}
    split = stratify_groups(membership, sizes, fractions, seed=0)
    assert (split == stratify_groups(membership, sizes, fractions, seed=0)).all()
    for name, f in fractions.items():
        mask = split == name
        assert abs(sizes[mask].sum() / sizes.sum() - f) < 0.01
        # every class's groups split close to the fractions, the rarest (~9 groups) to the nearest group
        for k in range(membership.shape[1]):
            assert abs(membership[mask, k].sum() - f * membership[:, k].sum()) <= max(1, 0.01 * membership[:, k].sum())
    with pytest.raises(ValueError, match="sum to 1"):
        stratify_groups(membership, sizes, {"train": 0.5, "test": 0.4})
    with pytest.raises(ValueError, match="needs a class"):
        stratify_groups(np.zeros((3, 2), dtype=bool), np.ones(3), fractions)


def test_nested_train_subsets():
    rng = np.random.default_rng(0)
    n = 2000
    ids = pd.Index([f"img{i:05d}" for i in range(n)])
    labels = pd.DataFrame(rng.random((n, 4)) < [0.001, 0.01, 0.1, 0.5], index=ids, columns=list("abcd")).astype(int)
    labels.iloc[7, 0] = 1  # >= 1 positive per label
    strata = pd.Series(rng.choice(["x", "y", "z"], n, p=[0.6, 0.3, 0.1]), index=ids)
    subsets = nested_train_subsets(labels, strata, [1024, 256, 64])
    again = nested_train_subsets(labels, strata, [64, 256, 1024])  # deterministic, any order
    assert all(subsets[size].equals(again[size]) for size in subsets)
    previous = set(ids)
    for size in (1024, 256, 64):
        subset = subsets[size]
        assert len(subset) == size and set(subset) <= previous
        assert (labels.loc[subset].sum() > 0).all()
        shares = strata.loc[subset].value_counts(normalize=True)
        assert (abs(shares - strata.value_counts(normalize=True)) < 0.05).all()
        previous = set(subset)
    with pytest.raises(ValueError, match="no training positives"):
        nested_train_subsets(labels.assign(e=0), strata, [64])
