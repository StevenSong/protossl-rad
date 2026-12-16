import json
import os
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image

from protossl_rad.models import VisionTransformer, load_pretrained
from protossl_rad.supproto import (
    PROTOVIT_LRS,
    TIE_TOLERANCE,
    SupProto,
    TrainConfig,
    eval_transform,
    label_pos_weight,
    project,
    train,
    train_transform,
)

VIT = {"img_size": 56, "patch_size": 14, "embed_dim": 32, "depth": 2, "num_heads": 4, "layerscale": 1e-5}
N_LABELS, PPL = 3, 2
PREPROCESSING = {"image_size": 56, "mean": [0.5] * 3, "std": [0.25] * 3}
CONFIG = TrainConfig(
    warm_epochs=1,
    joint_epochs=2,
    joint_lr_step_epochs=1,
    batch_size_per_gpu=4,
    num_workers=0,
    autocast_dtype=None,
    log_every=2,
)


def make_model(seed=0):
    torch.manual_seed(seed)
    vit = VisionTransformer(**VIT)
    with torch.no_grad():
        for t in [*vit.parameters(), *vit.buffers()]:
            t.add_(0.1 * torch.randn_like(t))
    return SupProto(backbone=vit, n_labels=N_LABELS, n_prototypes_per_label=PPL)


class Toy(torch.utils.data.Dataset):
    # every label has positives and negatives
    def __init__(self, n, seed=0):
        gen = torch.Generator().manual_seed(seed)
        self.images = torch.randn(n, 3, 56, 56, generator=gen)
        self.labels = (torch.rand(n, N_LABELS, generator=gen) < 0.5).long()
        self.labels[0], self.labels[1] = 1, 0

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return {"image": self.images[i], "label": self.labels[i]}


def run_train(model, data, out, val=None, config=CONFIG):
    return train(
        model,
        train_dataset=data,
        train_labels=data.labels,
        label_names=["a", "b", "c"],
        val_dataset=val,
        config=config,
        output_dir=str(out),
        device=torch.device("cpu"),
        vit_config=VIT,
        preprocessing=PREPROCESSING,
        meta={"label_set": "toy"},
    )


def run_project(model, data, out, val=None, pos_weight=None, meta=None):
    return project(
        model,
        label_names=["a", "b", "c"],
        train_dataset=data,
        val_dataset=val,
        pos_weight=pos_weight,
        config=CONFIG,
        output_dir=str(out),
        device=torch.device("cpu"),
        vit_config=VIT,
        preprocessing=PREPROCESSING,
        meta={"label_set": "toy"} if meta is None else meta,
        image_keys=[f"toy/{i}" for i in range(len(data))],
    )


def reload(path):
    # the SupProto of an export
    backbone, bank, info = load_pretrained(str(path))
    model = SupProto(
        backbone=backbone, n_labels=N_LABELS, n_prototypes_per_label=info["meta"]["n_prototypes_per_label"]
    )
    model.bank.load_state_dict(bank.state_dict())
    model.bank.tie_tolerance = bank.tie_tolerance
    return model, info


def read_metrics(out):
    with open(os.path.join(out, "metrics.jsonl")) as f:
        return [json.loads(line) for line in f]


def test_transforms():
    image = Image.fromarray(torch.randint(0, 256, (630, 518), dtype=torch.uint8).numpy()).convert("RGB")
    torch.manual_seed(0)
    assert train_transform()(image).shape == (3, 518, 518)
    x = eval_transform()(image)
    assert x.shape == (3, 518, 518)
    # eval: deterministic, short edge to 518 then center crop (here: the 518 x 518 middle rows)
    assert torch.equal(x, eval_transform()(image))


def test_label_pos_weight():
    labels = torch.tensor([[1, 0], [0, 0], [1, 1], [0, 0]])
    torch.testing.assert_close(label_pos_weight(labels), torch.tensor([1.0, 3.0]))
    with pytest.raises(ValueError):
        label_pos_weight(torch.tensor([[1, 0], [1, 0]]))


def test_train_end_to_end(tmp_path):
    model = make_model()
    data, val = Toy(8), Toy(6, seed=1)
    last_layer = model.last_layer.weight.clone()
    backbone = {k: v.clone() for k, v in model.backbone.state_dict().items()}
    final = run_train(model, data, tmp_path, val=val)

    # the last layer is never trained, the backbone is
    assert torch.equal(model.last_layer.weight, last_layer)
    assert any(not torch.equal(v, model.backbone.state_dict()[k]) for k, v in backbone.items())

    metrics = read_metrics(tmp_path)
    start = metrics[0]
    assert start["event"] == "start" and start["iters_per_epoch"] == 2 and start["images_seen"] == 3 * 2 * 4
    train_records = [m for m in metrics if m["event"] == "train"]
    assert [m["stage"] for m in train_records] == ["warm", "joint", "joint"]
    assert train_records[0]["lr_backbone"] == PROTOVIT_LRS["warm"]["backbone"]
    # StepLR x0.1 after each joint epoch here (step 1)
    assert train_records[1]["lr_backbone"] == PROTOVIT_LRS["joint"]["backbone"]
    assert train_records[2]["lr_backbone"] == pytest.approx(0.1 * PROTOVIT_LRS["joint"]["backbone"])
    assert {"crs_ent", "clst", "sep", "l1", "orth", "coh", "subproto_sep"} <= train_records[0].keys()
    epochs = [m for m in metrics if m["event"] == "epoch"]
    assert [m["epoch"] for m in epochs] == [0, 1, 2]
    assert all(m["val_images"] == 6 and set(m["val_auroc"]) == {"a", "b", "c"} for m in epochs)
    assert all(m["val_loss"] == pytest.approx(m["val_loss"]) for m in epochs)  # finite
    assert final == epochs[-1]
    assert not any(m["event"] == "project" for m in metrics) and metrics[-1]["event"] == "export"

    # the export: the trained, latent bank
    latent_backbone, latent_bank, info = load_pretrained(str(tmp_path / "protossl_export.pth"))
    torch.testing.assert_close(latent_bank.prototypes, model.bank.prototypes)
    assert latent_bank.tie_tolerance is None
    for k, v in model.backbone.state_dict().items():
        torch.testing.assert_close(latent_backbone.state_dict()[k], v)
    meta = info["meta"]
    assert meta["pipeline_stage"] == "learn-prototypes-supervised" and meta["projected"] is False
    assert meta["objective"] == "supproto" and meta["label_names"] == ["a", "b", "c"]
    assert meta["n_prototypes_per_label"] == PPL and meta["label_set"] == "toy"
    assert info["preprocessing"] == PREPROCESSING


def test_project_end_to_end(tmp_path):
    model = make_model()
    data, val = Toy(10), Toy(6, seed=1)
    run_train(model, data, tmp_path / "train", val=val)
    latent = model.bank.prototypes.clone()
    record = run_project(model, data, tmp_path / "project", val=val, meta={"label_set": "toy", "x": 1})
    assert record["projected"] == N_LABELS * PPL and record["source_reproduced"] == 1.0
    assert record["val_images"] == 6
    assert [m["event"] for m in read_metrics(tmp_path / "project")] == ["start", "project", "export"]

    _, bank, info = load_pretrained(str(tmp_path / "project" / "protossl_export.pth"))
    torch.testing.assert_close(bank.prototypes, model.bank.prototypes)
    assert not torch.equal(bank.prototypes, latent)
    assert bank.tie_tolerance == TIE_TOLERANCE
    assert info["meta"] == {"label_set": "toy", "x": 1, "projected": True, "n_projected": N_LABELS * PPL}

    # provenance: each prototype is the tokens of a positive image of its label, at the recorded patches
    prov = torch.load(tmp_path / "project" / "projection.pt", weights_only=True)
    model.eval()
    with torch.no_grad():
        tokens = model.tokens(data.images)
    for p in range(N_LABELS * PPL):
        i = int(prov["indices"][p])
        assert prov["image_keys"][p] == f"toy/{i}"
        assert data.labels[i, p // PPL] == 1
        torch.testing.assert_close(model.bank.prototypes[p], tokens[i, prov["patches"][p]])
    assert prov["grid_size"] == [4, 4]


def test_project_from_the_export_matches_the_trained_model(tmp_path):
    # projecting a learn-prototypes-supervised export = projecting the model it was exported from
    model = make_model()
    data, val = Toy(10), Toy(6, seed=1)
    run_train(model, data, tmp_path / "train", val=val)
    again, info = reload(tmp_path / "train" / "protossl_export.pth")
    pos_weight = torch.tensor(info["meta"]["pos_weight"])
    trained = run_project(model, data, tmp_path / "a", val=val, pos_weight=pos_weight)
    reloaded = run_project(again, data, tmp_path / "b", val=val, pos_weight=pos_weight)
    assert torch.equal(model.bank.prototypes, again.bank.prototypes)
    assert reloaded["val_macro_auroc"] == pytest.approx(trained["val_macro_auroc"])
    a, b = (torch.load(tmp_path / d / "projection.pt", weights_only=True) for d in "ab")
    assert a.keys() == b.keys()
    for k, v in a.items():
        assert torch.equal(v, b[k]) if isinstance(v, torch.Tensor) else v == b[k], k


def test_train_plateau_schedule(tmp_path, monkeypatch):
    # ProtoSSL's fine-tuning: the joint lrs from the start, x0.1 after plateau_patience epochs without a lower
    # val_loss, early stopping after early_stopping_patience such epochs, the model of the lowest val_loss exported
    from protossl_rad.supproto import _train

    losses, states = iter([3.0, 2.0, 2.5, 2.4, 2.6, 1.0]), []

    def validate(run, dataset, pos_weight):
        states.append({k: v.clone() for k, v in run.model.state_dict().items()})
        return {"val_loss": next(losses)}

    monkeypatch.setattr(_train._Run, "validate", validate)
    model = make_model()
    last_layer = model.last_layer.weight.clone()
    config = TrainConfig(
        schedule="plateau",
        plateau_patience=1,
        early_stopping_patience=3,
        drop_path_rate=0.1,
        batch_size_per_gpu=4,
        num_workers=0,
        autocast_dtype=None,
        log_every=2,
    )
    run_train(model, Toy(8), tmp_path, val=Toy(6, seed=1), config=config)
    metrics = read_metrics(tmp_path)
    epochs = [m for m in metrics if m["event"] == "epoch"]
    assert [m["epoch"] for m in epochs] == [0, 1, 2, 3, 4]  # stopped before the 6th loss
    assert [m["epochs_without_improvement"] for m in epochs] == [0, 0, 1, 2, 3]
    assert all(m["selected_epoch"] == (0 if m["epoch"] == 0 else 1) for m in epochs)
    train_records = [m for m in metrics if m["event"] == "train"]
    assert all(m["stage"] == "joint" for m in train_records)
    joint = PROTOVIT_LRS["joint"]["backbone"]
    assert [m["lr_backbone"] for m in train_records] == pytest.approx([joint] * 4 + [0.1 * joint])
    assert metrics[0]["images_seen"] is None
    # the model in place and exported is epoch 1's, its last layer untrained
    for k, v in model.state_dict().items():
        assert torch.equal(v, states[1][k]), k
    assert torch.equal(model.last_layer.weight, last_layer)
    trained, info = reload(tmp_path / "protossl_export.pth")
    torch.testing.assert_close(trained.bank.prototypes, states[1]["bank.prototypes"])
    assert info["meta"]["selected_epoch"] == 1 and info["meta"]["selected_val_loss"] == 2.0
    assert info["meta"]["epochs"] == 5 and info["meta"]["train_config"]["drop_path_rate"] == 0.1
    assert [b.drop_path_rate for b in model.backbone.blocks] == pytest.approx([0.0, 0.1])

    # max_epochs ends it too
    losses = iter([3.0, 2.0, 1.0])
    run_train(make_model(), Toy(10), tmp_path / "max", val=Toy(6, seed=1), config=replace(config, max_epochs=2))
    assert [m["epoch"] for m in read_metrics(tmp_path / "max") if m["event"] == "epoch"] == [0, 1]
    with pytest.raises(ValueError, match="validation"):
        run_train(make_model(), Toy(10), tmp_path / "noval", config=config)
    with pytest.raises(ValueError, match="schedule"):
        run_train(make_model(), Toy(10), tmp_path / "bad", config=replace(config, schedule="cosine"))


def test_train_keeps_the_last_batch_and_exports_epochs(tmp_path):
    # by default ProtoSSL MCRN's epoch length (the last partial batch kept), and its trajectory exports
    model = make_model()
    data = Toy(10)
    config = replace(CONFIG, export_epochs=(1, 2))
    run_train(model, data, tmp_path, config=config)
    metrics = read_metrics(tmp_path)
    # 10 images, 4 per batch: 3 iterations per epoch, the last of 2 images
    assert metrics[0]["iters_per_epoch"] == 3 and metrics[0]["images_seen"] == 3 * 10
    assert [m["iteration"] for m in metrics if m["event"] == "epoch"] == [3, 6, 9]
    exports = [m for m in metrics if m["event"] == "export"]
    assert [os.path.basename(m["path"]) for m in exports] == [
        "protossl_export_epoch001.pth",
        "protossl_export_epoch002.pth",
        "protossl_export.pth",
    ]
    assert [m["epochs"] for m in exports] == [1, 2, 3]
    for name, epochs in (("protossl_export_epoch001.pth", 1), ("protossl_export_epoch002.pth", 2)):
        _, bank, info = load_pretrained(str(tmp_path / name))
        assert info["meta"]["epochs"] == epochs and info["meta"]["iterations"] == 3 * epochs
        assert info["meta"]["projected"] is False and tuple(info["meta"]["train_config"]["export_epochs"]) == (1, 2)
        assert not torch.equal(bank.prototypes, model.bank.prototypes)  # trained on after the export
    _, bank, info = load_pretrained(str(tmp_path / "protossl_export.pth"))
    torch.testing.assert_close(bank.prototypes, model.bank.prototypes)
    assert info["meta"]["epochs"] == 3 and not info["meta"]["train_config"]["drop_last"]
    # ProtoViT's drop_last: 2 whole batches per epoch
    run_train(make_model(), data, tmp_path / "drop-last", config=replace(CONFIG, drop_last=True))
    start = read_metrics(tmp_path / "drop-last")[0]
    assert start["iters_per_epoch"] == 2 and start["images_seen"] == 3 * 2 * 4


@pytest.mark.parametrize("export_epochs", [(3,), (0,), (2, 1), (1, 1)])
def test_train_rejects_bad_export_epochs(tmp_path, export_epochs):
    with pytest.raises(ValueError, match="export_epochs"):
        run_train(make_model(), Toy(8), tmp_path, config=replace(CONFIG, export_epochs=export_epochs))


def test_train_rejects_export_epochs_with_the_plateau_schedule(tmp_path):
    config = replace(CONFIG, schedule="plateau", export_epochs=(1,))
    with pytest.raises(ValueError, match="export_epochs"):
        run_train(make_model(), Toy(8), tmp_path, val=Toy(4, seed=1), config=config)


def test_train_rejects_bad_inputs(tmp_path):
    data = Toy(8)
    with pytest.raises(ValueError, match="labels"):
        run_train(SupProto(backbone=VisionTransformer(**VIT), n_labels=2, n_prototypes_per_label=PPL), data, tmp_path)
    with pytest.raises(ValueError, match="image_keys"):
        project(
            make_model(),
            label_names=["a", "b", "c"],
            train_dataset=data,
            val_dataset=None,
            pos_weight=None,
            config=CONFIG,
            output_dir=str(tmp_path),
            device=torch.device("cpu"),
            vit_config=VIT,
            preprocessing=PREPROCESSING,
            meta={},
            image_keys=["toy/0"],
        )


def _ddp_worker(rank, world, port, out):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        model = make_model()
        data = Toy(13)
        run_train(model, data, f"{out}/train", val=Toy(5, seed=1))
        run_project(model, data, f"{out}/project", val=Toy(5, seed=1))
        state = {"bank": model.bank.prototypes.detach(), "backbone": model.backbone.state_dict()}
        torch.save(state, f"{out}/rank{rank}.pt")
        # the plateau schedule: every rank stops and keeps the same epoch (val_loss is all-reduced)
        model = make_model()
        config = replace(CONFIG, schedule="plateau", max_epochs=4, plateau_patience=0, early_stopping_patience=2)
        run_train(model, data, f"{out}/plateau", val=Toy(5, seed=1), config=config)
        torch.save(model.state_dict(), f"{out}/plateau-rank{rank}.pt")
        # ProtoViT's drop_last: 6 images per rank -> 1 iteration
        run_train(make_model(), data, f"{out}/drop-last", config=replace(CONFIG, drop_last=True, joint_epochs=0))
    finally:
        dist.destroy_process_group()


def test_train_and_project_ddp(tmp_path):
    # 2 CPU ranks: identical models at the end, rank 0 writes the outputs, validation covers every image once
    port = 29500 + os.getpid() % 1000
    mp.spawn(_ddp_worker, args=(2, port, str(tmp_path)), nprocs=2, join=True)
    a, b = (torch.load(tmp_path / f"rank{r}.pt", weights_only=True) for r in range(2))
    torch.testing.assert_close(a["bank"], b["bank"])
    for k in a["backbone"]:
        torch.testing.assert_close(a["backbone"][k], b["backbone"][k])
    metrics = read_metrics(tmp_path / "train")
    # 13 images over 2 ranks: DistributedSampler pads to 7 per rank, 4 per batch -> 2 iterations per epoch (the
    # second of 3 images per rank)
    assert metrics[0]["world_size"] == 2 and metrics[0]["iters_per_epoch"] == 2
    assert metrics[0]["images_seen"] == 3 * 14
    assert all(m["val_images"] == 5 for m in metrics if m["event"] == "epoch")
    projection = next(m for m in read_metrics(tmp_path / "project") if m["event"] == "project")
    assert projection["val_images"] == 5 and projection["projected"] == N_LABELS * PPL
    _, bank, _ = load_pretrained(str(tmp_path / "project" / "protossl_export.pth"))
    torch.testing.assert_close(bank.prototypes, a["bank"])
    drop_last = read_metrics(tmp_path / "drop-last")[0]
    assert drop_last["iters_per_epoch"] == 1 and drop_last["images_seen"] == 2 * 4
    a, b = (torch.load(tmp_path / f"plateau-rank{r}.pt", weights_only=True) for r in range(2))
    for k in a:
        torch.testing.assert_close(a[k], b[k])
    _, bank, info = load_pretrained(str(tmp_path / "plateau" / "protossl_export.pth"))
    torch.testing.assert_close(bank.prototypes, a["bank.prototypes"])
    epochs = [m for m in read_metrics(tmp_path / "plateau") if m["event"] == "epoch"]
    assert info["meta"]["selected_epoch"] == min(range(len(epochs)), key=lambda i: epochs[i]["val_loss"])
