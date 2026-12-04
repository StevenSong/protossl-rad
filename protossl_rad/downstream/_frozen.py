# frozen downstream transfer of a pretrained prototype bank (ProtoSSL's ECG pipeline without fine-tuning: pila for a
# ProtoSSL bank, rila for a SupProto bank, the same steps): assign prototypes to the downstream labels on the training
# images, push them class-restricted onto the training images, then fit a logistic regression probe on the pushed
# prototypes' activations and score it with patient-bootstrap intervals

import json
import os
from collections.abc import Iterable, Mapping

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ..models import VisionTransformer
from ..probing import L2_GRID, _interval, _patient_index, auroc, average_precision, fit_probe, patient_resample
from ..prototypes import PrototypeBank, subtract_cls
from ..supproto import SupProto, WithIndex, push_prototypes
from ._assign import Assignment, assign_prototypes

PARTS = ("train", "val", "test")
# a pushed prototype reproduces its push match when its activation on the source image is within this of 1
REPRODUCED = 1e-3


def preprocessing_transform(preprocessing: dict) -> transforms.Compose:
    # an export's preprocessing as linear_probe applies it: short edge to the training crop size, center crop
    size = preprocessing["image_size"]
    return transforms.Compose(
        [
            transforms.Resize(size),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(preprocessing["mean"], preprocessing["std"]),
        ]
    )


@torch.no_grad()
def bank_activations(
    backbone: VisionTransformer,
    bank: PrototypeBank,
    batches: Iterable[dict],
    device: torch.device,
    autocast_dtype: torch.dtype | None = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """
    over batches of {"image", "label", "source_id"}: "activations" (N, P) float32 image-level activations (the
    backbone under autocast, the tokens matched in float32, as linear_probe and push), "labels" (N, C), "source_ids" (N,)
    """
    rows = {"activations": [], "labels": [], "source_ids": []}
    for batch in batches:
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=autocast_dtype or torch.float32, enabled=autocast_dtype is not None):
            out = backbone.forward_features(images)
        tokens = subtract_cls(out["x_norm_clstoken"].float(), out["x_norm_patchtokens"].float())
        grid = (images.shape[-2] // backbone.patch_size, images.shape[-1] // backbone.patch_size)
        rows["activations"].append(bank(tokens, grid).activations.float().cpu())
        rows["labels"].append(batch["label"].cpu())
        rows["source_ids"].append(batch["source_id"].cpu())
    return {k: torch.cat(v) for k, v in rows.items()}


@torch.no_grad()
def assigned_supproto(
    backbone: VisionTransformer, bank: PrototypeBank, indices: torch.Tensor, chunk_size: int | None = None
) -> SupProto:
    """
    a SupProto whose label l owns the source bank's prototypes indices[l] (C, K), in that order (ProtoSSL's
    PrototypeAssigner.convert_to_proto_classifier), matched as the source bank (its tie_tolerance). shares the
    backbone; its last layer is ProtoViT's class connections, unused by the frozen probe
    """
    n_labels, n_per_label = indices.shape
    model = SupProto(
        backbone=backbone,
        n_labels=n_labels,
        n_prototypes_per_label=n_per_label,
        n_subprototypes=bank.n_subprototypes,
        radius=bank.radius,
        chunk_size=chunk_size,
    )
    model.bank.prototypes.copy_(bank.prototypes[indices.flatten().to(bank.prototypes.device)])
    model.bank.tie_tolerance = bank.tie_tolerance
    return model


def _positive_labels(batches: Iterable[dict]) -> Iterable[dict]:
    # push only considers images positive for a prototype's label; unknown labels count as not positive
    for batch in batches:
        yield {**batch, "label": (batch["label"] == 1).long()}


def _scores(scores: torch.Tensor, labels: torch.Tensor, label_names: list[str]) -> dict:
    per_auroc, per_ap = auroc(scores, labels), average_precision(scores, labels)
    return {
        "macro_auroc": float(per_auroc.nanmean()),
        "macro_auprc": float(per_ap.nanmean()),
        "auroc": {name: float(a) for name, a in zip(label_names, per_auroc)},
        "auprc": {name: float(a) for name, a in zip(label_names, per_ap)},
    }


def probe(
    features: Mapping[str, torch.Tensor],
    labels: Mapping[str, torch.Tensor],
    source_ids: Mapping[str, torch.Tensor],
    label_names: list[str],
    *,  # enforce kwargs
    l2_grid: Iterable[float] = L2_GRID,
    n_boot: int = 1000,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[dict, dict[str, torch.Tensor]]:
    """
    features / labels / source_ids: part -> (N, D) / (N, C) / (N,), with "train" (fit) and "val" (picks the L2 weight
    by macro AUROC; unused for a single weight), every other part is scored. one logistic regression per label on
    features standardized with the train statistics (linear_probe's fit_probe). returns the report (per scored part:
    AUROC / AUPRC per label and macro, with 95% patient-bootstrap intervals) and part -> (N, C) probabilities
    """
    l2_grid = list(l2_grid)
    x_train = features["train"].float().to(device)
    mean, std = x_train.mean(0), x_train.std(0).clamp(min=1e-6)
    z = {p: (x.float().to(device) - mean) / std for p, x in features.items()}
    y_train = labels["train"].to(device)
    fits = {l2: fit_probe(z["train"], y_train, l2) for l2 in l2_grid}
    val_by_l2 = {}
    if len(l2_grid) > 1:
        for l2, (w, b) in fits.items():
            val_by_l2[l2] = float(auroc((z["val"] @ w + b).cpu(), labels["val"]).nanmean())
        best = max(val_by_l2, key=val_by_l2.get)
    else:
        best = l2_grid[0]
    w, b = fits[best]
    report = {"l2": best, "val_macro_auroc_by_l2": {str(k): v for k, v in val_by_l2.items()}, "parts": {}}
    probs = {}
    gen = torch.Generator().manual_seed(seed)
    for part in features:
        if part in ("train", "val"):
            continue
        logits = (z[part] @ w + b).cpu()
        probs[part] = torch.sigmoid(logits)
        r = _scores(logits, labels[part], label_names)
        order, starts, counts = _patient_index(source_ids[part])
        boot_auroc, boot_ap = [], []
        for _ in range(n_boot):
            idx = patient_resample(order, starts, counts, torch.randint(len(starts), (len(starts),), generator=gen))
            boot_auroc.append(auroc(logits[idx], labels[part][idx]))
            boot_ap.append(average_precision(logits[idx], labels[part][idx]))
        if n_boot:
            boot_auroc, boot_ap = torch.stack(boot_auroc), torch.stack(boot_ap)  # (n_boot, C)
            r["macro_auroc_ci"] = _interval(boot_auroc.nanmean(1))
            r["macro_auprc_ci"] = _interval(boot_ap.nanmean(1))
            r["auroc_ci"] = {n: _ci_or_none(boot_auroc[:, c]) for c, n in enumerate(label_names)}
            r["auprc_ci"] = {n: _ci_or_none(boot_ap[:, c]) for c, n in enumerate(label_names)}
        r["n_positive"] = {n: int((labels[part][:, c] == 1).sum()) for c, n in enumerate(label_names)}
        report["parts"][part] = r
    return report, probs


def _ci_or_none(x: torch.Tensor) -> list[float] | None:
    # a label with no positives in the part has no interval
    return None if x.isnan().all() else _interval(x)


def _loader(dataset: Dataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=True, shuffle=False)


def _save(obj, path: str) -> None:
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run_frozen(
    *,  # enforce kwargs
    backbone: VisionTransformer,
    bank: PrototypeBank,
    datasets: Mapping[str, Dataset],
    label_names: list[str],
    n_per_label: int,
    output_dir: str,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 8,
    seed: int = 0,
    n_boot: int = 1000,
    l2_grid: Iterable[float] = L2_GRID,
    autocast_dtype: torch.dtype | None = torch.bfloat16,
    meta: dict | None = None,
) -> dict:
    """
    datasets: "train", "val", "test" -> datasets of {"image", "label", "source_id"} with the export's preprocessing
    (preprocessing_transform), labels (N, C) in label_names order. writes to output_dir:
        assigned_bank.pt  label_names, the source prototype ids per label, the assigned prototypes before and after
                          the push, and the push provenance (train dataset index, matched patches, activation)
        features.pt       part -> pushed prototypes' activations, labels, source_ids
        probs.pt          scored part -> (N, C) probe probabilities
        report.json       split sizes, assignment and push summaries, the probe report
    returns the report
    """
    missing = set(PARTS) - set(datasets)
    if missing:
        raise ValueError(f"datasets needs {sorted(missing)}")
    if device.type != "cuda":
        autocast_dtype = None
    os.makedirs(output_dir, exist_ok=True)
    backbone.to(device).eval()
    bank.to(device)
    loaders = {p: _loader(datasets[p], batch_size, num_workers) for p in PARTS}

    print(f"activations of all {bank.n_prototypes} prototypes on {len(datasets['train'])} training images")
    train = bank_activations(backbone, bank, loaders["train"], device, autocast_dtype)
    assignment: Assignment = assign_prototypes(train["activations"].to(device), train["labels"], n_per_label, seed=seed)
    model = assigned_supproto(backbone, bank, assignment.indices, bank.chunk_size).to(device).eval()
    assigned = model.bank.prototypes.detach().cpu().clone()

    print(f"push of {model.bank.n_prototypes} assigned prototypes")
    push_loader = _loader(WithIndex(datasets["train"]), batch_size, num_workers)
    candidates, pushed = push_prototypes(model, _positive_labels(push_loader), autocast_dtype=autocast_dtype)
    _save(
        {
            "label_names": list(label_names),
            "source_indices": assignment.indices,
            "association": assignment.association,
            "prototypes_assigned": assigned,
            "prototypes_pushed": model.bank.prototypes.detach().cpu().clone(),
            "tie_tolerance": model.bank.tie_tolerance,
            "push": {k: v.cpu() for k, v in candidates._asdict().items()},
        },
        os.path.join(output_dir, "assigned_bank.pt"),
    )

    features = {}
    for part in PARTS:
        print(f"activations of the pushed prototypes on {part} ({len(datasets[part])} images)")
        features[part] = bank_activations(backbone, model.bank, loaders[part], device, autocast_dtype)
    _save(features, os.path.join(output_dir, "features.pt"))

    probe_report, probs = probe(
        {p: f["activations"] for p, f in features.items()},
        {p: f["labels"] for p, f in features.items()},
        {p: f["source_ids"] for p, f in features.items()},
        list(label_names),
        l2_grid=l2_grid,
        n_boot=n_boot,
        seed=seed,
        device=device,
    )
    _save(probs, os.path.join(output_dir, "probs.pt"))

    # each pushed prototype on its own source image: 1 when the match reproduces the pushed patches
    source = features["train"]["activations"][candidates.indices.cpu()[pushed.cpu()], pushed.cpu().nonzero()[:, 0]]
    chosen = assignment.association.gather(0, assignment.indices.T)  # (K, C) effect sizes of the assigned prototypes
    report = {
        "meta": dict(meta or {}),
        "label_names": list(label_names),
        "n_per_label": n_per_label,
        "source_prototypes": bank.n_prototypes,
        "splits": {
            p: {
                "images": len(f["labels"]),
                "patients": int(f["source_ids"].unique().numel()),
                "positives": {n: int((f["labels"][:, c] == 1).sum()) for c, n in enumerate(label_names)},
            }
            for p, f in features.items()
        },
        "assignment": {
            "objective": float(chosen.sum()),
            "effect_size": {
                n: {"mean": float(chosen[:, c].mean()), "min": float(chosen[:, c].min())}
                for c, n in enumerate(label_names)
            },
        },
        "push": {
            "pushed": int(pushed.sum()),
            "activation_median": float(candidates.activations[pushed].median()) if pushed.any() else None,
            "tie_tolerance": model.bank.tie_tolerance,
            "source_activation_min": float(source.min()) if len(source) else None,
            "source_reproduced": float((source >= 1 - REPRODUCED).float().mean()) if len(source) else None,
        },
        "probe": probe_report,
    }
    tmp = os.path.join(output_dir, "report.json.tmp")
    with open(tmp, "w") as f:
        json.dump(report, f, indent=2)
    os.replace(tmp, os.path.join(output_dir, "report.json"))
    return report
