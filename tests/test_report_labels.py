import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from protossl_rad.datasets.cxr import BaseCXRDataset
from protossl_rad.datasets.cxr._report_labels import CHEXBERT_LABELS, build_report_labels, combine_sections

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
def export(tmp_path):
    root = tmp_path / "labels" / "toy"
    write_export(root, "toy", SECTIONS)
    return root


def test_build_report_labels(export):
    labels = build_report_labels(str(export), dataset="toy")
    expected = combine_sections(list(SECTIONS.values()))
    pd.testing.assert_frame_equal(labels, expected, check_names=False, check_index_type=False)
    with pytest.raises(ValueError, match="expected"):
        build_report_labels(str(export), dataset="other")


def test_build_report_labels_checks_sha(export):
    with open(export / "impression" / "chexbert14" / "labels.csv", "a") as f:
        f.write("s4,,,,,,,,,,,,,,1.0\n")
    with pytest.raises(ValueError, match="sha256"):
        build_report_labels(str(export), dataset="toy")


class ToyDataset(BaseCXRDataset):
    name = "toy"
    report_labels_dataset = "toy"

    def __init__(self, *, dataset_path, split, views=None, min_short_edge=None, **_):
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
        )


def test_source_dataset_filters(tmp_path):
    common = dict(dataset_path=str(tmp_path), split="train")
    assert len(ToyDataset(**common)) == 6 and ToyDataset(**common).labels is None
    assert list(ToyDataset(**common, views=("frontal",))._df["image_id"]) == ["i0", "i1", "i3", "i4", "i5"]
    assert len(ToyDataset(**common, min_short_edge=601)) == 0
    # ids over every image of the dataset, whatever the selection
    assert ToyDataset(dataset_path=str(tmp_path), split="val").sample_ids.tolist() == [6]


@pytest.fixture
def toy_pretrain(export, tmp_path, monkeypatch):
    # ToyDataset registered as a pretraining dataset, with a metadata source file and the toy export
    from protossl_rad.datasets import cxr
    from protossl_rad.datasets.cxr import _data_manifest

    monkeypatch.setitem(cxr.DATASETS, "toy", ToyDataset)
    monkeypatch.setattr(_data_manifest, "PRETRAIN_DATASETS", [*_data_manifest.PRETRAIN_DATASETS, "toy"])
    monkeypatch.setattr(ToyDataset, "metadata_files", ("meta.csv",), raising=False)
    root = tmp_path / "toy-root"
    root.mkdir()
    (root / "meta.csv").write_text("a\n1\n")
    return {"toy": str(root)}, str(export)
