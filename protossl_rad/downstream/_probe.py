# the linear probe of ProtoSSL's pipeline (its scripts/_linear_probe.py + _eval_probs_bootstrapped.py) on a bank's
# embeddings: a logistic regression per label, AUROC / AUPRC with patient-bootstrap intervals

from collections.abc import Iterable, Mapping

import torch

from ..probing import L2_GRID, _interval, _patient_index, auroc, average_precision, fit_probe, patient_resample


def _scores(scores: torch.Tensor, labels: torch.Tensor, label_names: list[str]) -> dict:
    per_auroc, per_ap = auroc(scores, labels), average_precision(scores, labels)
    return {
        "macro_auroc": float(per_auroc.nanmean()),
        "macro_auprc": float(per_ap.nanmean()),
        "auroc": {name: float(a) for name, a in zip(label_names, per_auroc)},
        "auprc": {name: float(a) for name, a in zip(label_names, per_ap)},
    }


def probe(
    embeddings: Mapping[str, torch.Tensor],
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
    embeddings / labels / source_ids: part -> (N, D) / (N, C) / (N,), with "train" (fit) and "val" (picks the L2 weight
    by macro AUROC; unused for a single weight), every other part is scored. one logistic regression per label on
    embeddings standardized with the train statistics (linear_probe's fit_probe). returns the report (per scored part:
    AUROC / AUPRC per label and macro, with 95% patient-bootstrap intervals) and part -> (N, C) probabilities
    """
    l2_grid = list(l2_grid)
    x_train = embeddings["train"].float().to(device)
    mean, std = x_train.mean(0), x_train.std(0).clamp(min=1e-6)
    z = {p: (x.float().to(device) - mean) / std for p, x in embeddings.items()}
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
    for part in embeddings:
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
