# the linear probe of ProtoSSL's pipeline (its scripts/_linear_probe.py + _eval_probs_bootstrapped.py) on a bank's
# embeddings: a logistic regression per label, AUROC / AUPRC with patient-bootstrap intervals

from collections.abc import Mapping

import torch

from ..defines import UNKNOWN_LABEL
from ..probing import _interval, _patient_index, auroc, average_precision, fit_probe, patient_resample

# ProtoSSL's fixed sklearn LogisticRegression C (no selection on val, which would cost a fit per candidate)
PROBE_C = 5e-4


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
    part: str = "test",
    c: float = PROBE_C,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """
    embeddings / labels / source_ids: part -> (N, D) / (N, C) / (N,), with "train" (fit) and the part to score: test,
    or val for checkpoint selection (nothing is tuned on it here). one logistic regression per label on embeddings
    standardized with the train statistics, regularized as sklearn's LogisticRegression(C=c). returns the report (the
    scored part's AUROC / AUPRC per label and macro, with 95% patient-bootstrap intervals) and {part: (N, C) logits}.
    on the CPU, as ProtoSSL's
    """
    if part == "train" or not {"train", part} <= set(embeddings):
        raise ValueError(f"needs a train part and a part to score other than train, got {sorted(embeddings)}, {part}")
    x_train = embeddings["train"].float().cpu()
    mean, std = x_train.mean(0), x_train.std(0).clamp(min=1e-6)
    y_train = labels["train"].cpu()
    # sklearn minimizes C * (summed log loss) + |w|^2 / 2 per label; fit_probe minimizes the mean over the n_labels of
    # each label's mean log loss + l2 / 2 * |w|^2, the same optimum with l2 = 1 / (n_labels * C * known images)
    n_known = (y_train != UNKNOWN_LABEL).sum(0).clamp(min=1).float()
    w, b = fit_probe((x_train - mean) / std, y_train, 1 / (y_train.shape[1] * c * n_known))
    logits = (embeddings[part].float().cpu() - mean) / std @ w + b
    y = labels[part]
    r = _scores(logits, y, label_names)
    order, starts, counts = _patient_index(source_ids[part])
    gen = torch.Generator().manual_seed(seed)
    boot_auroc, boot_ap = [], []
    for _ in range(n_boot):
        idx = patient_resample(order, starts, counts, torch.randint(len(starts), (len(starts),), generator=gen))
        boot_auroc.append(auroc(logits[idx], y[idx]))
        boot_ap.append(average_precision(logits[idx], y[idx]))
    if n_boot:
        boot_auroc, boot_ap = torch.stack(boot_auroc), torch.stack(boot_ap)  # (n_boot, C)
        r["macro_auroc_ci"] = _interval(boot_auroc.nanmean(1))
        r["macro_auprc_ci"] = _interval(boot_ap.nanmean(1))
        r["auroc_ci"] = {n: _ci_or_none(boot_auroc[:, c]) for c, n in enumerate(label_names)}
        r["auprc_ci"] = {n: _ci_or_none(boot_ap[:, c]) for c, n in enumerate(label_names)}
    r["n_positive"] = {n: int((y[:, c] == 1).sum()) for c, n in enumerate(label_names)}
    return {"C": c, "parts": {part: r}}, {part: logits}


def _ci_or_none(x: torch.Tensor) -> list[float] | None:
    # a label with no positives in the part has no interval
    return None if x.isnan().all() else _interval(x)
