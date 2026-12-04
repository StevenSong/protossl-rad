import json
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image

from protossl_rad.models import VisionTransformer, load_pretrained
from protossl_rad.supproto import (
    PROTOVIT_LRS,
    SupProto,
    TrainConfig,
    eval_transform,
    label_pos_weight,
    push,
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
        push_dataset=data,
        val_dataset=val,
        config=config,
        output_dir=str(out),
        device=torch.device("cpu"),
        vit_config=VIT,
        preprocessing=PREPROCESSING,
        meta={"label_set": "toy"},
        image_keys=[f"toy/{i}" for i in range(len(data))],
    )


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
    data, val = Toy(10), Toy(6, seed=1)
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
    push = next(m for m in metrics if m["event"] == "push")
    assert push["pushed"] == N_LABELS * PPL and final == push

    # exports: pre-push = the trained bank before push, post-push = the model's final bank
    pre_backbone, pre_bank, pre_info = load_pretrained(str(tmp_path / "protossl_export_prepush.pth"))
    post_backbone, post_bank, post_info = load_pretrained(str(tmp_path / "protossl_export_push.pth"))
    torch.testing.assert_close(post_bank.prototypes, model.bank.prototypes)
    assert not torch.equal(pre_bank.prototypes, post_bank.prototypes)
    for k, v in model.backbone.state_dict().items():
        torch.testing.assert_close(pre_backbone.state_dict()[k], v)
        torch.testing.assert_close(post_backbone.state_dict()[k], v)
    assert pre_info["meta"]["pushed"] is False and post_info["meta"]["pushed"] is True
    assert post_info["meta"]["objective"] == "supproto" and post_info["meta"]["label_names"] == ["a", "b", "c"]
    assert post_info["meta"]["n_prototypes_per_label"] == PPL and post_info["meta"]["label_set"] == "toy"
    assert post_info["preprocessing"] == PREPROCESSING

    # push provenance: each prototype is the tokens of a positive image of its label, at the recorded patches
    prov = torch.load(tmp_path / "push.pt", weights_only=True)
    model.eval()
    with torch.no_grad():
        tokens = model.tokens(data.images)
    for p in range(N_LABELS * PPL):
        i = int(prov["indices"][p])
        assert prov["image_keys"][p] == f"toy/{i}"
        assert data.labels[i, p // PPL] == 1
        torch.testing.assert_close(model.bank.prototypes[p], tokens[i, prov["patches"][p]])
    assert prov["grid_size"] == [4, 4]


def test_push_only_matches_the_trained_push(tmp_path):
    # pushing a run's pre-push export gives that run's own post-push export and provenance
    model = make_model()
    data, val = Toy(10), Toy(6, seed=1)
    run_train(model, data, tmp_path / "train", val=val)
    backbone, bank, info = load_pretrained(str(tmp_path / "train" / "protossl_export_prepush.pth"))
    source = info["meta"]
    again = SupProto(backbone=backbone, n_labels=N_LABELS, n_prototypes_per_label=source["n_prototypes_per_label"])
    again.bank.load_state_dict(bank.state_dict())
    record = push(
        again,
        label_names=source["label_names"],
        push_dataset=data,
        val_dataset=val,
        pos_weight=torch.tensor(source["pos_weight"]),
        config=CONFIG,
        output_dir=str(tmp_path / "push"),
        device=torch.device("cpu"),
        vit_config=info["vit"],
        preprocessing=info["preprocessing"],
        meta={**source, "pushed_from": "prepush"},
        image_keys=[f"toy/{i}" for i in range(len(data))],
    )
    _, trained_bank, trained_info = load_pretrained(str(tmp_path / "train" / "protossl_export_push.pth"))
    _, pushed_bank, pushed_info = load_pretrained(str(tmp_path / "push" / "protossl_export_push.pth"))
    assert torch.equal(pushed_bank.prototypes, trained_bank.prototypes)
    assert pushed_bank.tie_tolerance == trained_bank.tie_tolerance is not None
    assert pushed_info["meta"] == {**trained_info["meta"], "pushed_from": "prepush"}
    trained_prov = torch.load(tmp_path / "train" / "push.pt", weights_only=True)
    pushed_prov = torch.load(tmp_path / "push" / "push.pt", weights_only=True)
    assert trained_prov.keys() == pushed_prov.keys()
    for k, v in trained_prov.items():
        assert torch.equal(v, pushed_prov[k]) if isinstance(v, torch.Tensor) else v == pushed_prov[k], k
    trained_record = next(m for m in read_metrics(tmp_path / "train") if m["event"] == "push")
    assert record["val_macro_auroc"] == pytest.approx(trained_record["val_macro_auroc"])
    assert [m["event"] for m in read_metrics(tmp_path / "push")] == ["start", "push", "export"]


def test_train_rejects_bad_inputs(tmp_path):
    data = Toy(8)
    with pytest.raises(ValueError, match="push_dataset"):
        train(
            make_model(),
            train_dataset=data,
            train_labels=data.labels,
            label_names=["a", "b", "c"],
            push_dataset=Toy(4),
            val_dataset=None,
            config=CONFIG,
            output_dir=str(tmp_path),
            device=torch.device("cpu"),
            vit_config=VIT,
            preprocessing=PREPROCESSING,
            meta={},
        )
    with pytest.raises(ValueError, match="labels"):
        run_train(SupProto(backbone=VisionTransformer(**VIT), n_labels=2, n_prototypes_per_label=PPL), data, tmp_path)


def _ddp_worker(rank, world, port, out):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        model = make_model()
        run_train(model, Toy(13), out, val=Toy(5, seed=1))
        state = {"bank": model.bank.prototypes.detach(), "backbone": model.backbone.state_dict()}
        torch.save(state, f"{out}/rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_train_ddp(tmp_path):
    # 2 CPU ranks: identical models at the end, rank 0 writes the outputs, validation covers every image once
    port = 29500 + os.getpid() % 1000
    mp.spawn(_ddp_worker, args=(2, port, str(tmp_path)), nprocs=2, join=True)
    a, b = (torch.load(tmp_path / f"rank{r}.pt", weights_only=True) for r in range(2))
    torch.testing.assert_close(a["bank"], b["bank"])
    for k in a["backbone"]:
        torch.testing.assert_close(a["backbone"][k], b["backbone"][k])
    metrics = read_metrics(tmp_path)
    # 13 images over 2 ranks with drop_last: 6 per rank, 4 per batch -> 1 iteration per epoch
    assert metrics[0]["world_size"] == 2 and metrics[0]["iters_per_epoch"] == 1
    assert all(m["val_images"] == 5 for m in metrics if m["event"] in ("epoch", "push"))
    _, bank, _ = load_pretrained(str(tmp_path / "protossl_export_push.pth"))
    torch.testing.assert_close(bank.prototypes, a["bank"])
