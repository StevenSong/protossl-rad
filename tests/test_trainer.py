import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from protossl_rad import trainer
from protossl_rad.datasets import cxr
from protossl_rad.datasets.cxr._label_set import file_sha256
from protossl_rad.defines import UNKNOWN_LABEL
from protossl_rad.downstream import assigned_supproto, preprocessing_transform
from protossl_rad.models import VisionTransformer, load_pretrained, make_export
from protossl_rad.prototypes import PrototypeBank
from protossl_rad.supproto import TIE_TOLERANCE
from protossl_rad.tools import probe_embeddings

VIT = {"img_size": 56, "patch_size": 14, "embed_dim": 32, "depth": 2, "num_heads": 4, "layerscale": 1e-5}
PREPROCESSING = {"image_size": 56, "mean": [0.5] * 3, "std": [0.25] * 3}
LABELS = ["a", "b", "c"]
SPLITS = {"train": (16, 0), "val": (8, 1), "test": (10, 2)}
COMMON = ["--batch-size-per-gpu", "4", "--num-workers", "0", "--float32"]


class ToyDownstream(torch.utils.data.Dataset):
    # a downstream dataset as BaseCXRDataset looks to the trainer: 2 images per patient, every label with positives
    # and negatives, one unknown label
    name = "toy-downstream"

    def __init__(
        self,
        *,
        dataset_path,
        split,
        views=None,
        transform=None,
        unknown=True,
        label_subset=None,
        train_subset=None,
        build_cache=False,
    ):
        n, seed = SPLITS[split]
        gen = torch.Generator().manual_seed(seed)
        self.pixels = torch.randint(0, 256, (n, 56, 56), generator=gen, dtype=torch.uint8)
        self.labels = (torch.rand(n, len(LABELS), generator=gen) < 0.5).long()
        self.labels[0], self.labels[1] = 1, 0
        if unknown:
            self.labels[2, 0] = UNKNOWN_LABEL
        self.label_names = list(LABELS)
        if label_subset is not None:
            self.labels = self.labels[:, [LABELS.index(label) for label in label_subset]]
            self.label_names = list(label_subset)
        self.source_ids = torch.arange(n) // 2
        self._df = pd.DataFrame({"image_id": [f"{split}-{i}" for i in range(n)]})
        if train_subset is not None:  # the first train_subset images
            assert split == "train"
            self.pixels, self.labels = self.pixels[:train_subset], self.labels[:train_subset]
            self.source_ids, self._df = self.source_ids[:train_subset], self._df[:train_subset]
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        image = Image.fromarray(self.pixels[i].numpy()).convert("RGB")
        return {"image": self.transform(image), "label": self.labels[i], "source_id": self.source_ids[i]}


TOY_DATA = ["--dataset", ToyDownstream.name, "/nonexistent/toy"]


@pytest.fixture
def toy_downstream(monkeypatch):
    monkeypatch.setitem(cxr.DATASETS, ToyDownstream.name, ToyDownstream)
    monkeypatch.setattr(trainer, "DOWNSTREAM_DATASETS", [ToyDownstream.name])
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setenv("SLURM_NTASKS", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    return TOY_DATA


def make_source_export(path, n_prototypes=12, meta=None):
    # a pretrained bank (a ProtoSSL MCR export's shape), saved as an export
    torch.manual_seed(0)
    vit = VisionTransformer(**VIT)
    with torch.no_grad():
        for t in [*vit.parameters(), *vit.buffers()]:
            t.add_(0.1 * torch.randn_like(t))
    bank = PrototypeBank(n_prototypes=n_prototypes, n_subprototypes=4, dim=VIT["embed_dim"])
    export = make_export(
        backbone=vit.state_dict(),
        prototypes=bank.prototypes,
        vit=VIT,
        radius=bank.radius,
        preprocessing=PREPROCESSING,
        meta={"objective": "toy"} if meta is None else meta,
    )
    torch.save(export, path)
    return str(path), file_sha256(str(path))


def stage(name, out, weights, data, *extra):
    weights, sha = weights
    trainer.main(
        [
            "--pipeline-stage",
            name,
            "--output-dir",
            str(out),
            "--pretrained-weights",
            weights,
            "--pretrained-weights-sha256",
            sha,
            *data,
            *COMMON,
            *extra,
        ]
    )
    export = out / "protossl_export.pth"
    return (str(export), file_sha256(str(export))) if export.exists() else None


def read_metrics(out):
    with open(out / "metrics.jsonl") as f:
        return [json.loads(line) for line in f]


def test_ila_stages_end_to_end(tmp_path, toy_downstream):
    source = make_source_export(tmp_path / "source.pth")
    _, source_bank, _ = load_pretrained(source[0])

    # learn-prototype-assignments: 2 source prototypes per label
    assigned = stage(
        "learn-prototype-assignments", tmp_path / "assign", source, toy_downstream, "--n-prototypes-per-label", "2"
    )
    assignment = torch.load(tmp_path / "assign" / "assignment.pt", weights_only=True)
    indices = assignment["selected_indices_by_class"]
    assert assignment["label_names"] == LABELS
    assert indices.shape == (3, 2) and len(indices.flatten().unique()) == 6
    assert assignment["association_matrix"].shape == (12, 3)
    backbone, bank, info = load_pretrained(assigned[0])
    torch.testing.assert_close(bank.prototypes, source_bank.prototypes[indices.flatten()])
    meta = info["meta"]
    assert meta["pipeline_stage"] == "learn-prototype-assignments" and meta["objective"] == "assigned"
    assert meta["label_names"] == LABELS and meta["n_prototypes_per_label"] == 2 and meta["projected"] is False
    assert meta["pretrained_weights_sha256"] == source[1] and meta["source_meta"] == {"objective": "toy"}
    assert meta["dataset"] == ToyDownstream.name
    assert [m["event"] for m in read_metrics(tmp_path / "assign")] == ["start", "assign"]

    # project-prototypes-supervised: each prototype onto a train image positive for its label (the unknown label of
    # image 2 doesn't count), which it matches again there (the tie tolerance)
    projected = stage("project-prototypes-supervised", tmp_path / "project", assigned, toy_downstream)
    record = next(m for m in read_metrics(tmp_path / "project") if m["event"] == "project")
    assert record["projected"] == 6 and record["source_reproduced"] == 1.0
    assert record["tie_tolerance"] == TIE_TOLERANCE and "val_images" not in record  # no downstream validation
    _, projected_bank, projected_info = load_pretrained(projected[0])
    assert projected_bank.tie_tolerance == TIE_TOLERANCE
    projected_meta = projected_info["meta"]
    assert projected_meta["projected"] is True and projected_meta["n_projected"] == 6
    assert projected_meta["pipeline_stage"] == "project-prototypes-supervised"
    assert projected_meta["source_meta"] == {"objective": "toy"}  # the assigned export's meta, kept
    assert projected_meta["projection"]["pretrained_weights_sha256"] == assigned[1]
    prov = torch.load(tmp_path / "project" / "projection.pt", weights_only=True)
    train = ToyDownstream(dataset_path="", split="train", transform=trainer.preprocessing_transform(PREPROCESSING))
    model = assigned_supproto(backbone, bank, torch.arange(6).view(3, 2))
    for p in range(6):
        i = int(prov["indices"][p])
        assert prov["image_keys"][p] == f"{ToyDownstream.name}/train-{i}"
        assert train.labels[i, p // 2] == 1
        with torch.no_grad():
            tokens = model.tokens(train[i]["image"][None])[0]
        torch.testing.assert_close(projected_bank.prototypes[p], tokens[prov["patches"][p]])

    # compute-embeddings, then the probe
    assert stage("compute-embeddings", tmp_path / "embed", projected, toy_downstream) is None
    embeddings = torch.load(tmp_path / "embed" / "embeddings.pt", weights_only=True)
    assert embeddings["label_names"] == LABELS
    for part, (n, _) in SPLITS.items():
        assert embeddings[part]["embeddings"].shape == (n, 6)
        assert embeddings[part]["source_ids"].tolist() == (torch.arange(n) // 2).tolist()
        assert embeddings[part]["image_keys"][1] == f"{ToyDownstream.name}/{part}-1"
    probe_embeddings.main(
        [
            "--prototype-embeddings",
            str(tmp_path / "embed" / "embeddings.pt"),
            "--output-path",
            str(tmp_path / "probe"),
            "--n-boot",
            "20",
        ]
    )
    with open(tmp_path / "probe" / "report.json") as f:
        report = json.load(f)
    assert set(report["parts"]) == {"test"} and report["n_images"] == {"train": 16, "val": 8, "test": 10}
    assert report["embeddings_meta"]["pretrained_weights_sha256"] == projected[1]
    probs = torch.load(tmp_path / "probe" / "probs.pt", weights_only=True)
    assert probs["test"]["probs"].shape == (10, 3) and len(probs["test"]["image_keys"]) == 10


def test_stages_check_their_inputs(tmp_path, toy_downstream):
    source = make_source_export(tmp_path / "source.pth")
    with pytest.raises(ValueError, match="sha256"):
        stage("compute-embeddings", tmp_path / "a", (source[0], "0" * 64), toy_downstream)
    with pytest.raises(ValueError, match="no label-specific bank"):
        stage("project-prototypes-supervised", tmp_path / "b", source, toy_downstream)
    with pytest.raises(ValueError, match="downstream dataset"):
        stage("learn-prototypes-supervised", tmp_path / "c", source, toy_downstream)
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "x").touch()
    with pytest.raises(FileExistsError):
        stage("compute-embeddings", tmp_path / "d", source, toy_downstream)
    with pytest.raises(ValueError, match="not a downstream dataset"):
        stage("compute-embeddings", tmp_path / "e", source, ["--dataset", "mimic-cxr", "/nonexistent"])
    # exports from before the rename recorded the projection as "pushed"
    meta = {"label_names": LABELS, "n_prototypes_per_label": 4, "pushed": True}
    legacy = make_source_export(tmp_path / "legacy.pth", meta=meta)
    with pytest.raises(ValueError, match="already projected"):
        stage("project-prototypes-supervised", tmp_path / "f", legacy, toy_downstream)
    other = make_source_export(tmp_path / "other.pth", meta={**meta, "pushed": False, "label_names": ["x", "y", "z"]})
    with pytest.raises(ValueError, match="has labels"):
        stage("project-prototypes-supervised", tmp_path / "g", other, toy_downstream)


def test_source_ids_are_distinct_across_datasets():
    a, b = ToyDownstream(dataset_path="", split="val"), ToyDownstream(dataset_path="", split="test")
    ids = trainer.Data.source_ids(torch.utils.data.ConcatDataset([a, b]))
    assert ids.tolist() == [*(np.arange(8) // 2), *(4 + np.arange(10) // 2)]


class ToyLabelSet:
    # stands in for a label set's Data (binary labels, as SupProto training needs) over ToyDownstream images
    upstream = True

    def __init__(self):
        self.label_names = list(LABELS)
        self.provenance = {"label_set": "toy"}

    def split(self, split, transform):
        return torch.utils.data.ConcatDataset(
            [ToyDownstream(dataset_path="", split=split, transform=transform, unknown=False)]
        )


def learn_from(weights, out, *extra):
    args = trainer.parse_args(
        [
            "--pipeline-stage",
            "learn-prototypes-supervised",
            "--output-dir",
            str(out),
            "--pretrained-weights",
            weights[0],
            "--pretrained-weights-sha256",
            weights[1],
            *TOY_DATA,
            *COMMON,
            *extra,
        ]
    )
    trainer.learn_prototypes_supervised(args, ToyLabelSet(), torch.device("cpu"))


def test_learn_prototypes_supervised_from_an_export(tmp_path, toy_downstream, monkeypatch):
    # an assigned export (and its projection) starts learn-prototypes-supervised with its backbone and bank: with no
    # epochs, the export written is the one it started from, unprojected and matched exactly as ProtoViT
    monkeypatch.setattr(trainer, "DINOV2_PREPROCESSING", PREPROCESSING)
    monkeypatch.setattr(trainer, "train_transform", lambda: preprocessing_transform(PREPROCESSING))
    source = make_source_export(tmp_path / "source.pth")
    assigned = stage(
        "learn-prototype-assignments", tmp_path / "assign", source, toy_downstream, "--n-prototypes-per-label", "2"
    )
    projected = stage("project-prototypes-supervised", tmp_path / "project", assigned, toy_downstream)
    for name, start in [("assigned", assigned), ("projected", projected)]:
        learn_from(start, tmp_path / f"learn-{name}", "--warm-epochs", "0", "--joint-epochs", "0")
        start_backbone, start_bank, start_info = load_pretrained(start[0])
        backbone, bank, info = load_pretrained(str(tmp_path / f"learn-{name}" / "protossl_export.pth"))
        assert torch.equal(bank.prototypes, start_bank.prototypes) and bank.tie_tolerance is None
        for k, v in start_backbone.state_dict().items():
            assert torch.equal(backbone.state_dict()[k], v), k
        meta = info["meta"]
        assert meta["pipeline_stage"] == "learn-prototypes-supervised" and meta["projected"] is False
        assert meta["source_meta"] == start_info["meta"] and meta["pretrained_weights_sha256"] == start[1]
        assert meta["n_prototypes_per_label"] == 2 and meta["label_set"] == "toy"
        assert info["vit"] == start_info["vit"] and info["preprocessing"] == PREPROCESSING

    # and it trains from there
    learn_from(assigned, tmp_path / "learn", "--warm-epochs", "0", "--joint-epochs", "1")
    _, bank, _ = load_pretrained(str(tmp_path / "learn" / "protossl_export.pth"))
    _, assigned_bank, _ = load_pretrained(assigned[0])
    assert not torch.equal(bank.prototypes, assigned_bank.prototypes)

    with pytest.raises(ValueError, match="no label-specific bank"):
        learn_from(source, tmp_path / "a")
    with pytest.raises(ValueError, match="prototypes per label"):
        learn_from(assigned, tmp_path / "b", "--n-prototypes-per-label", "3")
    monkeypatch.setattr(trainer, "DINOV2_PREPROCESSING", {**PREPROCESSING, "image_size": 518})
    with pytest.raises(ValueError, match="preprocessing"):
        learn_from(assigned, tmp_path / "c")


def test_label_subset(tmp_path, toy_downstream):
    source = make_source_export(tmp_path / "source.pth")
    subset = ["--label-subset", "c", "a", "--n-prototypes-per-label", "2"]
    assigned = stage("learn-prototype-assignments", tmp_path / "assign", source, toy_downstream, *subset)
    assignment = torch.load(tmp_path / "assign" / "assignment.pt", weights_only=True)
    assert assignment["label_names"] == ["c", "a"] and assignment["selected_indices_by_class"].shape == (2, 2)
    meta = load_pretrained(assigned[0])[2]["meta"]
    assert meta["label_names"] == ["c", "a"] and meta["label_subset"] == ["c", "a"]
    # the projection checks the bank's labels against the data's
    with pytest.raises(ValueError, match="has labels"):
        stage("project-prototypes-supervised", tmp_path / "project", assigned, toy_downstream)
    stage("project-prototypes-supervised", tmp_path / "project2", assigned, toy_downstream, "--label-subset", "c", "a")
    with pytest.raises(ValueError, match="are for a downstream dataset"):
        argv = "--pipeline-stage compute-embeddings --output-dir x --pretrained-weights w --pretrained-weights-sha256 s"
        argv += " --label-set ls --label-set-sha256 h --dataset mimic-cxr m --label-subset a"
        trainer.Data(trainer.parse_args(argv.split()))


def test_train_subset(tmp_path, toy_downstream):
    # the train split only: assignment, projection and the probe's training images; val and test whole
    source = make_source_export(tmp_path / "source.pth")
    assigned = stage(
        "learn-prototype-assignments",
        tmp_path / "assign",
        source,
        toy_downstream,
        "--train-subset",
        "12",
        "--n-prototypes-per-label",
        "2",
    )
    assert read_metrics(tmp_path / "assign")[0]["train_images"] == 12
    assert load_pretrained(assigned[0])[2]["meta"]["train_subset"] == 12
    stage("compute-embeddings", tmp_path / "embed", assigned, toy_downstream, "--train-subset", "12")
    embeddings = torch.load(tmp_path / "embed" / "embeddings.pt", weights_only=True)
    assert [len(embeddings[p]["labels"]) for p in ("train", "val", "test")] == [12, 8, 10]
