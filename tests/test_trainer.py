import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from protossl_rad import trainer
from protossl_rad.datasets import _image_cache, file_sha256
from protossl_rad.datasets.cxr import _data_manifest, _manifest_labels
from protossl_rad.datasets.cxr._data_manifest import (
    DATA_FILE,
    DATA_MANIFEST_FORMAT,
    PROVENANCE_FILE,
    data_table_bytes,
    image_set_sha256,
)
from protossl_rad.defines import UNKNOWN_LABEL
from protossl_rad.downstream import assigned_supproto, preprocessing_transform
from protossl_rad.models import VisionTransformer, load_pretrained, make_export
from protossl_rad.prototypes import PrototypeBank
from protossl_rad.supproto import TIE_TOLERANCE
from protossl_rad.tools import probe_embeddings, stage_runs, verify_runs

VIT = {"img_size": 56, "patch_size": 14, "embed_dim": 32, "depth": 2, "num_heads": 4, "layerscale": 1e-5}
PREPROCESSING = {"image_size": 56, "mean": [0.5] * 3, "std": [0.25] * 3}
LABELS = ["a", "b", "c"]
SPLITS = {"train": (16, 0), "val": (8, 1), "test": (10, 2)}
COMMON = ["--batch-size-per-gpu", "4", "--num-workers", "0", "--float32"]
DOWNSTREAM, PRETRAIN = "toy-downstream", "toy-pretrain"
# train images 0-7 are training subset 8, 0-11 subset 12
TRAIN_SUBSETS = {8: range(8), 12: range(8, 12)}


def read_toy_labels(path: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"image_id": str}).set_index("image_id")


def encode_uncertain_unknown(raw: pd.DataFrame) -> pd.DataFrame:
    # positive -> 1, uncertain -> UNKNOWN_LABEL, else 0
    return pd.DataFrame(np.where(raw == 1, 1, np.where(raw == -1, UNKNOWN_LABEL, 0)), raw.index, raw.columns)


def write_toy_manifest(root, images, name, role, unknown, label_set="toy"):
    """
    a data manifest of 2 images per patient, every label with positives and negatives, and (unknown) one uncertain
    label (UNKNOWN_LABEL by the "toy" label set's encoding); label set "toy-negative" reads the same file uncertain ->
    0. returns the trainer's data options
    """
    rows, raw = [], {}
    for split, (n, seed) in SPLITS.items():
        gen = torch.Generator().manual_seed(seed)
        pixels = torch.randint(0, 256, (n, 56, 56), generator=gen, dtype=torch.uint8)
        labels = (torch.rand(n, len(LABELS), generator=gen) < 0.5).long()
        labels[0], labels[1] = 1, 0
        if unknown:
            labels[2, 0] = -1
        for i in range(n):
            image_id = f"{split}-{i:02d}"
            rel = f"{split}/{image_id}.png"
            (images / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels[i].numpy()).save(images / rel)
            subset = next((size for size, ids in TRAIN_SUBSETS.items() if i in ids), None) if split == "train" else None
            rows.append(
                dict(
                    dataset=name,
                    image_id=image_id,
                    patient_id=f"{split}-p{i // 2:02d}",
                    study_id=image_id,
                    split=split,
                    view_raw="PA",
                    view="frontal",
                    rel_path=rel,
                    width=56,
                    height=56,
                    train_subset=subset,
                )
            )
            raw[image_id] = labels[i].tolist()
    root.mkdir(parents=True)
    table = pd.DataFrame(rows)
    (root / DATA_FILE).write_bytes(data_table_bytes(table))
    rel = f"sources/{name}/labels.csv"
    (root / rel).parent.mkdir(parents=True)
    pd.DataFrame(list(raw.values()), pd.Index(list(raw), name="image_id"), LABELS).to_csv(root / rel)
    source = {"root": "manifest", "path": rel, "reader": "test-csv", "files": {rel: file_sha256(root / rel)}}
    entry = dict(label_names=LABELS, key="image_id", coding="chexbert", datasets={name: source})
    provenance = {
        "format": DATA_MANIFEST_FORMAT,
        "role": role,
        "datasets": {name: {}},
        "image_set_sha256": image_set_sha256(table),
        "label_sets": {
            "toy": {**entry, "encoding": "test-uncertain-unknown"},
            "toy-negative": {**entry, "encoding": "chexbert-uncertain-negative"},
        },
        "files": {DATA_FILE: file_sha256(root / DATA_FILE), rel: file_sha256(root / rel)},
    }
    (root / PROVENANCE_FILE).write_text(json.dumps(provenance))
    return [
        "--data-manifest",
        str(root),
        "--labels",
        label_set,
        "--dataset",
        name,
        str(images),
    ]


@pytest.fixture
def toy_env(tmp_path, monkeypatch):
    monkeypatch.setattr(_data_manifest, "DOWNSTREAM_DATASETS", [DOWNSTREAM])
    monkeypatch.setattr(_data_manifest, "PRETRAIN_DATASETS", [PRETRAIN])
    monkeypatch.setitem(_manifest_labels.READERS, "test-csv", read_toy_labels)
    monkeypatch.setitem(_manifest_labels.ENCODINGS, "test-uncertain-unknown", ("chexbert", encode_uncertain_unknown))
    monkeypatch.setattr(_image_cache, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setenv("SLURM_NTASKS", "1")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.fixture
def toy_downstream(toy_env, tmp_path):
    return write_toy_manifest(tmp_path / "manifest", tmp_path / "images", DOWNSTREAM, "downstream", unknown=True)


@pytest.fixture
def toy_pretrain(toy_env, tmp_path):
    # binary labels, as SupProto training needs
    return write_toy_manifest(
        tmp_path / "pre", tmp_path / "pre-images", PRETRAIN, "pretrain", unknown=False, label_set="toy-negative"
    )


def toy_split(data, split):
    args = trainer.parse_args(
        ["--pipeline-stage", "compute-embeddings", "--output-dir", "x"]
        + ["--pretrained-weights", "w", *data]
    )
    return trainer.Data(args).split(split, preprocessing_transform(PREPROCESSING)).datasets[0]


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
    trainer.main(
        [
            "--pipeline-stage",
            name,
            "--output-dir",
            str(out),
            "--pretrained-weights",
            weights[0],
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
    assert meta["datasets"] == {DOWNSTREAM: toy_downstream[-1]} and meta["label_set"] == "toy"
    assert meta["data_manifest_sha256"] == file_sha256(f"{toy_downstream[1]}/{PROVENANCE_FILE}")
    assert meta["label_encoding"] == "test-uncertain-unknown"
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
    train = toy_split(toy_downstream, "train")
    model = assigned_supproto(backbone, bank, torch.arange(6).view(3, 2))
    for p in range(6):
        i = int(prov["indices"][p])
        assert prov["image_keys"][p] == f"{DOWNSTREAM}/train-{i:02d}"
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
        assert embeddings[part]["source_ids"].tolist() == toy_split(toy_downstream, part).source_ids.tolist()
        assert embeddings[part]["image_keys"][1] == f"{DOWNSTREAM}/{part}-01"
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
    assert set(report["parts"]) == {"test"} and report["part"] == "test"  # test by default
    assert report["n_images"] == {"train": 16, "test": 10}
    assert report["embeddings_meta"]["pretrained_weights_sha256"] == projected[1]
    probs = torch.load(tmp_path / "probe" / "probs.pt", weights_only=True)
    assert set(probs) == {"test"} and probs["test"]["probs"].shape == (10, 3)
    assert len(probs["test"]["image_keys"]) == 10
    # val only with --part val, a run of its own
    probe_embeddings.main(
        [
            "--prototype-embeddings",
            str(tmp_path / "embed" / "embeddings.pt"),
            "--output-path",
            str(tmp_path / "probe-val"),
            "--n-boot",
            "20",
            "--part",
            "val",
        ]
    )
    with open(tmp_path / "probe-val" / "report.json") as f:
        report = json.load(f)
    assert set(report["parts"]) == {"val"} and report["n_images"] == {"train": 16, "val": 8}
    probs = torch.load(tmp_path / "probe-val" / "probs.pt", weights_only=True)
    assert set(probs) == {"val"} and probs["val"]["source_ids"].tolist() == embeddings["val"]["source_ids"].tolist()
    torch.testing.assert_close(probs["val"]["probs"], torch.sigmoid(probs["val"]["logits"]))


def test_stages_check_their_inputs(tmp_path, toy_downstream):
    source = make_source_export(tmp_path / "source.pth")
    with pytest.raises(ValueError, match="no label-specific bank"):
        stage("project-prototypes-supervised", tmp_path / "b", source, toy_downstream)
    with pytest.raises(ValueError, match="no label-specific bank"):
        stage("learn-prototypes-supervised", tmp_path / "c", source, toy_downstream)
    torch.save(VisionTransformer(**VIT).state_dict(), tmp_path / "weights.pth")  # backbone weights, not an export
    with pytest.raises(ValueError, match="supproto-direct"):
        stage("learn-prototypes-supervised", tmp_path / "c2", (str(tmp_path / "weights.pth"),), toy_downstream)
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "x").touch()
    with pytest.raises(FileExistsError):
        stage("compute-embeddings", tmp_path / "d", source, toy_downstream)
    with pytest.raises(ValueError, match="--dataset gave"):
        stage("compute-embeddings", tmp_path / "e", source, toy_downstream[:-2] + ["mimic-cxr", "/nonexistent"])
    with pytest.raises(ValueError, match="has no label set"):
        stage("compute-embeddings", tmp_path / "e", source, [*toy_downstream, "--labels", "chexbert14"])
    # exports from before the rename recorded the projection as "pushed"
    meta = {"label_names": LABELS, "n_prototypes_per_label": 4, "pushed": True}
    legacy = make_source_export(tmp_path / "legacy.pth", meta=meta)
    with pytest.raises(ValueError, match="already projected"):
        stage("project-prototypes-supervised", tmp_path / "f", legacy, toy_downstream)
    other = make_source_export(tmp_path / "other.pth", meta={**meta, "pushed": False, "label_names": ["x", "y", "z"]})
    with pytest.raises(ValueError, match="has labels"):
        stage("project-prototypes-supervised", tmp_path / "g", other, toy_downstream)


def test_source_ids_are_distinct_across_datasets():
    a, b = SimpleNamespace(source_ids=torch.arange(8) // 2), SimpleNamespace(source_ids=torch.arange(10) // 2)
    ids = trainer.Data.source_ids(SimpleNamespace(datasets=[a, b]))
    assert ids.tolist() == [*(np.arange(8) // 2), *(4 + np.arange(10) // 2)]


def learn_from(weights, out, data, *extra):
    args = trainer.parse_args(
        [
            "--pipeline-stage",
            "learn-prototypes-supervised",
            "--output-dir",
            str(out),
            "--pretrained-weights",
            weights[0],
            *data,
            *COMMON,
            *extra,
        ]
    )
    trainer.resolve_weights(args)
    trainer.learn_prototypes_supervised(args, trainer.Data(args), torch.device("cpu"))


def test_learn_prototypes_supervised_from_an_export(tmp_path, toy_pretrain, monkeypatch):
    # an assigned export (and its projection) starts learn-prototypes-supervised with its backbone and bank: with no
    # epochs, the export written is the one it started from, unprojected and matched exactly as ProtoViT
    monkeypatch.setattr(trainer, "DINOV2_PREPROCESSING", PREPROCESSING)
    monkeypatch.setattr(trainer, "train_transform", lambda: preprocessing_transform(PREPROCESSING))
    source = make_source_export(tmp_path / "source.pth")
    assigned = stage(
        "learn-prototype-assignments", tmp_path / "assign", source, toy_pretrain, "--n-prototypes-per-label", "2"
    )
    projected = stage("project-prototypes-supervised", tmp_path / "project", assigned, toy_pretrain)
    for name, start in [("assigned", assigned), ("projected", projected)]:
        learn_from(start, tmp_path / f"learn-{name}", toy_pretrain, "--warm-epochs", "0", "--joint-epochs", "0")
        start_backbone, start_bank, start_info = load_pretrained(start[0])
        backbone, bank, info = load_pretrained(str(tmp_path / f"learn-{name}" / "protossl_export.pth"))
        assert torch.equal(bank.prototypes, start_bank.prototypes) and bank.tie_tolerance is None
        for k, v in start_backbone.state_dict().items():
            assert torch.equal(backbone.state_dict()[k], v), k
        meta = info["meta"]
        assert meta["pipeline_stage"] == "learn-prototypes-supervised" and meta["projected"] is False
        assert meta["source_meta"] == start_info["meta"] and meta["pretrained_weights_sha256"] == start[1]
        assert meta["n_prototypes_per_label"] == 2 and meta["label_set"] == "toy-negative"
        assert info["vit"] == start_info["vit"] and info["preprocessing"] == PREPROCESSING

    # and it trains from there
    learn_from(assigned, tmp_path / "learn", toy_pretrain, "--warm-epochs", "0", "--joint-epochs", "1")
    _, bank, _ = load_pretrained(str(tmp_path / "learn" / "protossl_export.pth"))
    _, assigned_bank, _ = load_pretrained(assigned[0])
    assert not torch.equal(bank.prototypes, assigned_bank.prototypes)

    with pytest.raises(ValueError, match="no label-specific bank"):
        learn_from(source, tmp_path / "a", toy_pretrain)
    with pytest.raises(ValueError, match="prototypes per label"):
        learn_from(assigned, tmp_path / "b", toy_pretrain, "--n-prototypes-per-label", "3")
    monkeypatch.setattr(trainer, "DINOV2_PREPROCESSING", {**PREPROCESSING, "image_size": 518})
    with pytest.raises(ValueError, match="preprocessing"):
        learn_from(assigned, tmp_path / "c", toy_pretrain)


def test_fine_tune_stages_end_to_end(tmp_path, toy_env, monkeypatch):
    # ProtoSSL's -ft arm on downstream data: assigned export -> learn-prototypes-supervised (plateau schedule, early
    # stopping, ProtoViT's drop path) -> project-prototypes-supervised -> compute-embeddings
    monkeypatch.setattr(trainer, "DINOV2_PREPROCESSING", PREPROCESSING)
    monkeypatch.setattr(trainer, "train_transform", lambda: preprocessing_transform(PREPROCESSING))
    data = write_toy_manifest(
        tmp_path / "manifest", tmp_path / "images", DOWNSTREAM, "downstream", unknown=False, label_set="toy-negative"
    )
    source = make_source_export(tmp_path / "source.pth")
    assigned = stage("learn-prototype-assignments", tmp_path / "assign", source, data, "--n-prototypes-per-label", "2")
    tuned = stage(
        "learn-prototypes-supervised", tmp_path / "ft", assigned, data, "--max-epochs", "3", "--plateau-patience", "0"
    )
    metrics = read_metrics(tmp_path / "ft")
    epochs = [m for m in metrics if m["event"] == "epoch"]
    assert 1 <= len(epochs) <= 3 and all(m["val_images"] == 8 for m in epochs)
    _, bank, info = load_pretrained(tuned[0])
    _, assigned_bank, _ = load_pretrained(assigned[0])
    assert not torch.equal(bank.prototypes, assigned_bank.prototypes)
    meta = info["meta"]
    config = meta["train_config"]
    assert config["schedule"] == "plateau" and config["drop_path_rate"] == 0.1
    assert config["max_epochs"] == 3 and config["plateau_patience"] == 0
    assert meta["selected_epoch"] == min(range(len(epochs)), key=lambda i: epochs[i]["val_loss"])
    assert meta["source_meta"]["objective"] == "assigned" and meta["n_prototypes_per_label"] == 2
    projected = stage("project-prototypes-supervised", tmp_path / "project", tuned, data)
    stage("compute-embeddings", tmp_path / "embed", projected, data)
    embeddings = torch.load(tmp_path / "embed" / "embeddings.pt", weights_only=False)
    assert embeddings["train"]["embeddings"].shape == (16, 6)
    assert embeddings["meta"]["source_meta"]["train_config"]["schedule"] == "plateau"  # the projection keeps the meta
    # upstream keeps ProtoViT's schedule; drop path 0.1 (ProtoViT's DeiT backbones) both ways
    args = trainer.parse_args(
        ["--pipeline-stage", "learn-prototypes-supervised", "--output-dir", "x", "--pretrained-weights", "w", *data]
    )
    assert trainer.learn_config(args, upstream=True).schedule == "protovit"
    config = trainer.learn_config(args, upstream=True)
    assert config.drop_path_rate == 0.1 and not config.drop_last and config.export_epochs == ()
    extra = ["--drop-last", "--export-epochs", "2", "4", "--drop-path-rate", "0"]
    args = trainer.parse_args(
        ["--pipeline-stage", "learn-prototypes-supervised", "--output-dir", "x", "--pretrained-weights", "w", *data]
        + extra
    )
    config = trainer.learn_config(args, upstream=True)
    assert config.drop_path_rate == 0.0 and config.drop_last and config.export_epochs == (2, 4)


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
    with pytest.raises(ValueError, match="must be one of"):
        stage("compute-embeddings", tmp_path / "x", assigned, toy_downstream, "--train-subset", "10")


def test_stages_check_the_bank_was_labelled_on_the_same_data(tmp_path, toy_downstream):
    # projection (and learning) from a labelled bank needs the images, label set and subsets it was labelled on
    source = make_source_export(tmp_path / "source.pth")
    extra = ["--n-prototypes-per-label", "2", "--train-subset", "12"]
    assigned = stage("learn-prototype-assignments", tmp_path / "assign", source, toy_downstream, *extra)
    with pytest.raises(ValueError, match="train_subset 12"):
        stage("project-prototypes-supervised", tmp_path / "a", assigned, toy_downstream)
    # the probe trains on the bank's training images
    with pytest.raises(ValueError, match="train_subset 12"):
        stage("compute-embeddings", tmp_path / "e", assigned, toy_downstream)
    with pytest.raises(ValueError, match="no label-specific bank"):
        stage("compute-embeddings", tmp_path / "u", source, toy_downstream)
    with pytest.raises(ValueError, match="label_set toy"):
        stage(
            "project-prototypes-supervised",
            tmp_path / "b",
            assigned,
            toy_downstream,
            *extra[2:],
            "--labels",
            "toy-negative",
        )
    stage("project-prototypes-supervised", tmp_path / "c", assigned, toy_downstream, *extra[2:])
    # before data manifests: the label set's images.csv sha256 only, checked as the image set
    meta = {"label_names": LABELS, "n_prototypes_per_label": 4, "pushed": False}
    image_set = load_pretrained(assigned[0])[2]["meta"]["image_set_sha256"]
    legacy = make_source_export(
        tmp_path / "legacy.pth", n_prototypes=12, meta={**meta, "label_set_images_sha256": image_set}
    )
    stage("project-prototypes-supervised", tmp_path / "d", legacy, toy_downstream)
    other = make_source_export(
        tmp_path / "other.pth", n_prototypes=12, meta={**meta, "label_set_images_sha256": "0" * 64}
    )
    with pytest.raises(ValueError, match="image_set_sha256"):
        stage("project-prototypes-supervised", tmp_path / "e", other, toy_downstream)


def test_learn_prototypes_supervised_takes_only_released_dinov2_weights(tmp_path, toy_pretrain):
    path = tmp_path / "backbone.pth"
    torch.save(VisionTransformer(**VIT).state_dict(), path)
    with pytest.raises(ValueError, match="neither an export nor the released"):
        learn_from((str(path), None), tmp_path / "learn", toy_pretrain)


def test_verify_runs(tmp_path, toy_downstream, capsys):
    # an ila chain run in node-local directories, then published elsewhere (as slurm/ila.sh does)
    source = make_source_export(tmp_path / "source.pth")
    local = tmp_path / "local"
    assigned = stage(
        "learn-prototype-assignments", local / "assign", source, toy_downstream, "--n-prototypes-per-label", "2"
    )
    projected = stage("project-prototypes-supervised", local / "project", assigned, toy_downstream)
    stage("compute-embeddings", local / "embed", projected, toy_downstream)
    embeddings = str(local / "embed" / "embeddings.pt")
    probe_embeddings.main(["--prototype-embeddings", embeddings, "--output-path", str(local / "probe"), "--n-boot", "5"])
    published = tmp_path / "published"
    shutil.copytree(local, published)
    shutil.rmtree(local)
    capsys.readouterr()

    # each recorded input is a given output (by sha256, not by its node-local path) or the file still at its path
    assert verify_runs.verify([str(published)]) == []
    out = capsys.readouterr().out
    assert out.count("unchanged at its path") == 1  # the source export, the chain's starting point
    for name in ["assign/protossl_export.pth", "project/protossl_export.pth", "embed/embeddings.pt"]:
        assert f"= {published / name}" in out
    assert out.count("label set toy's files unchanged") == 3

    # one run without the rest of its chain: its input isn't at its node-local path any more
    problems = verify_runs.verify([str(published / "project")])
    assert len(problems) == 1 and "is gone" in problems[0]

    # a changed starting point
    shutil.copy(source[0], tmp_path / "source.bak")
    make_source_export(tmp_path / "source.pth", n_prototypes=10)
    problems = verify_runs.verify([str(published)])
    assert len(problems) == 1 and "source.pth has sha256" in problems[0]
    shutil.copy(tmp_path / "source.bak", source[0])
    assert verify_runs.verify([str(published)]) == []

    # a changed label file of the manifest, then a changed manifest: every stage that read it fails
    manifest = Path(toy_downstream[1])
    labels = manifest / "sources" / DOWNSTREAM / "labels.csv"
    labels.write_text(labels.read_text() + "\n")
    problems = verify_runs.verify([str(published)])
    assert len(problems) == 3 and all("differs from the label file" in p for p in problems)
    provenance = json.loads((manifest / PROVENANCE_FILE).read_text())
    provenance["files"]["sources/x.csv"] = "0" * 64
    (manifest / PROVENANCE_FILE).write_text(json.dumps(provenance))
    problems = verify_runs.verify([str(published)])
    assert len(problems) == 3 and all("provenance.json has sha256" in p for p in problems)
    with pytest.raises(SystemExit):
        verify_runs.main([str(published)])


# a code fingerprint (stage_runs.code_fingerprint's shape)
CODE = {"protossl_rad": "1" * 40, "pyproject.toml": "2" * 40, "uv.lock": "3" * 40}


def begin(stage_dir, options, job_id, code=CODE):
    return stage_runs.begin(stage_dir, "protossl_rad.trainer", options, job_id, commit="abc", code=code)


def run_stage(stage_dir, out, name, weights, data, *extra, code=CODE):
    # as slurm/ila.sh: begin, run into a staging dir, publish into the version dir, finish
    options = ["--pipeline-stage", name, "--pretrained-weights", weights, *data, *COMMON, *extra]
    action, version = begin(stage_dir, options, out.name, code)
    if action == "skip":
        return action, version
    trainer.main([*options, "--output-dir", str(out)])
    for f in out.iterdir():
        shutil.copy(f, version / f.name)
    stage_runs.finish(version)
    return action, version


def test_stage_runs(tmp_path, toy_downstream):
    source = make_source_export(tmp_path / "source.pth")
    runs = tmp_path / "runs" / "seed0" / "toy" / "pila"
    assign_dir, project_dir = runs / "learn-prototype-assignments", runs / "project-prototypes-supervised"
    assign = lambda job, *extra, code=CODE: run_stage(  # noqa: E731
        assign_dir, tmp_path / job, "learn-prototype-assignments", source[0], toy_downstream,
        "--n-prototypes-per-label", "2", *extra, code=code
    )
    project = lambda job: run_stage(  # noqa: E731
        project_dir,
        tmp_path / job,
        "project-prototypes-supervised",
        str(assign_dir / "latest" / "protossl_export.pth"),
        toy_downstream,
    )
    action, v1 = assign("1")
    assert action == "run" and v1.name == "v1-1" and (assign_dir / "latest").resolve() == v1
    record = json.loads((v1 / "run.json").read_text())
    assert record["options"]["pipeline_stage"] == "learn-prototype-assignments" and record["slurm_job_id"] == "1"
    assert record["commit"] == "abc" and record["code"] == CODE
    assert record["inputs"]["pretrained_weights"]["sha256"] == source[1]
    assert record["inputs"]["data_manifest"]["sha256"] == file_sha256(f"{toy_downstream[1]}/{PROVENANCE_FILE}")
    assert record["outputs"]["protossl_export.pth"] == file_sha256(v1 / "protossl_export.pth")
    assert not (v1 / stage_runs.PENDING).exists()
    assert project("2")[0] == "run"

    # the same options and inputs: skipped, also the stage reading its latest
    assert assign("3") == ("skip", v1)
    assert project("4")[0] == "skip"
    # other options: a new version, latest moves, and the next stage's input changed, so it runs again
    action, v2 = assign("5", "--seed", "1")
    assert action == "run" and v2.name == "v2-5" and (assign_dir / "latest").resolve() == v2
    action, p2 = project("6")
    assert action == "run" and p2.name == "v2-6"
    # a changed input
    make_source_export(tmp_path / "source.pth", n_prototypes=10)
    assert assign("7", "--seed", "1")[0] == "run"
    # a run that never finished: no run.json, latest stays, the next begin takes the next version
    embed = ["--pipeline-stage", "compute-embeddings", "--pretrained-weights", source[0], *toy_downstream]
    action, failed = begin(project_dir, embed, "8")
    assert action == "run" and (failed / stage_runs.PENDING).exists()
    assert (project_dir / "latest").resolve() == p2
    assert begin(project_dir, embed, "9")[1].name == "v4-9"
    with pytest.raises(ValueError, match="has no outputs"):
        stage_runs.finish(failed)

    # verify_runs on the latest dirs: the projection read the assignment's latest before it moved, until it runs again
    latest = [str(assign_dir / "latest"), str(project_dir / "latest")]
    problems = verify_runs.verify(latest)
    assert len(problems) == 1 and "the stage read" in problems[0]
    assert project("10")[1].name == "v5-10"
    assert verify_runs.verify(latest) == []

    # the same options and inputs at other code: a new version; then skipped at that code
    other = {**CODE, "protossl_rad": "4" * 40}
    action, v4 = assign("11", "--seed", "1", code=other)
    assert action == "run" and v4.name == "v4-11"
    assert assign("12", "--seed", "1", code=other) == ("skip", v4)
    with pytest.raises(ValueError, match="no code fingerprint"):
        begin(assign_dir, embed, "13", code=None)


def test_begin_resolved_is_begin(tmp_path, toy_downstream):
    # a stage that isn't a protossl_rad module passes its resolved options and its inputs' records
    source = make_source_export(tmp_path / "source.pth")
    options = ["--pipeline-stage", "compute-embeddings", "--pretrained-weights", source[0], *toy_downstream]
    stage_dir = tmp_path / "stage"
    action, v1 = begin(stage_dir, options, "1")
    (v1 / "out.txt").write_text("x")
    stage_runs.finish(v1)
    parsed = stage_runs.stage_options("protossl_rad.trainer", options)
    inputs = {
        "pretrained_weights": stage_runs.file_input(source[0]),
        "data_manifest": stage_runs.data_manifest_input(toy_downstream[1]),
    }
    resolved = lambda options, job: stage_runs.begin_resolved(  # noqa: E731
        stage_dir, "protossl_rad.trainer", options, inputs, job, "abc", CODE
    )
    assert resolved(parsed, "2") == ("skip", v1)
    # its options as Python values (tuples) compare as they read back from run.json
    assert resolved({**parsed, "dataset": [tuple(d) for d in parsed["dataset"]]}, "3") == ("skip", v1)
    assert resolved({**parsed, "seed": 1}, "4")[0] == "run"


def test_code_fingerprint(tmp_path):
    # git objects at a commit: a change outside the paths keeps it, one inside changes it
    def commit(files):
        for name, text in files.items():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(text)
        for args in [["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c"]]:
            subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)
        head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], check=True, capture_output=True)
        return stage_runs.code_fingerprint(tmp_path, head.stdout.decode().strip(), ("pkg", "uv.lock"))

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    first = commit({"pkg/a.py": "a = 1\n", "uv.lock": "x\n", "README.md": "x\n"})
    assert set(first) == {"pkg", "uv.lock"}
    assert commit({"README.md": "y\n"}) == first
    assert commit({"pkg/a.py": "a = 2\n"}) != first
    with pytest.raises(subprocess.CalledProcessError):
        stage_runs.code_fingerprint(tmp_path, "HEAD", ("missing",))
    # this repo's, as begin takes it
    assert set(stage_runs.code_fingerprint(stage_runs.REPO, "HEAD", stage_runs.CODE_PATHS)) == set(stage_runs.CODE_PATHS)
    assert stage_runs.REPO / "protossl_rad" / "tools" / "stage_runs.py" == Path(stage_runs.__file__).resolve()


def test_verify_runs_without_a_label_set(tmp_path, toy_pretrain, capsys):
    # an image-only stage's export (ProtoSSL MCR) records label_set None: the manifest is checked, no label files
    weights = tmp_path / "dinov2.pth"
    weights.write_bytes(b"weights")
    manifest = toy_pretrain[1]
    meta = {
        "pipeline_stage": "learn-prototypes",
        "pretrained_weights": str(weights),
        "pretrained_weights_sha256": file_sha256(str(weights)),
        "data_manifest": manifest,
        "data_manifest_sha256": file_sha256(f"{manifest}/{PROVENANCE_FILE}"),
        "label_set": None,
        "datasets": {PRETRAIN: toy_pretrain[-1]},
    }
    (tmp_path / "run").mkdir()
    export, _ = make_source_export(tmp_path / "run" / "protossl_export.pth", meta=meta)
    capsys.readouterr()
    assert verify_runs.verify([export]) == []
    assert "unchanged, no label set" in capsys.readouterr().out
    # its label files aren't read, its data.csv is
    labels = Path(manifest) / "sources" / PRETRAIN / "labels.csv"
    labels.write_text(labels.read_text() + "\n")
    assert verify_runs.verify([export]) == []
    data = Path(manifest) / DATA_FILE
    data.write_bytes(data.read_bytes() + b"\n")
    problems = verify_runs.verify([export])
    assert len(problems) == 1 and "doesn't match the checksum" in problems[0]


def test_stages_read_the_weights_latest_pointed_to_at_the_start(tmp_path, toy_downstream):
    # another stage's latest/ moving to a new run while this one runs: the stage reads and records the file it pointed
    # to when it started
    first = make_source_export(tmp_path / "v1.pth")
    second = make_source_export(tmp_path / "v2.pth", n_prototypes=10)
    latest = tmp_path / "latest.pth"
    latest.symlink_to(first[0])
    args = trainer.parse_args(
        ["--pipeline-stage", "learn-prototype-assignments", "--output-dir", str(tmp_path / "assign")]
        + ["--pretrained-weights", str(latest), *toy_downstream, *COMMON, "--n-prototypes-per-label", "2"]
    )
    trainer.resolve_weights(args)
    Path(args.output_dir).mkdir()
    latest.unlink()
    latest.symlink_to(second[0])
    trainer.learn_prototype_assignments(args, trainer.Data(args), torch.device("cpu"))
    meta = load_pretrained(str(tmp_path / "assign" / "protossl_export.pth"))[2]["meta"]
    assert meta["pretrained_weights"] == str(latest) and meta["pretrained_weights_realpath"] == first[0]
    assert meta["pretrained_weights_sha256"] == first[1]
    assert torch.load(tmp_path / "assign" / "assignment.pt", weights_only=True)["association_matrix"].shape[0] == 12
