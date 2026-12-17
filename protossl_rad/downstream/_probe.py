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
    c: float = PROBE_C,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """
    embeddings / labels / source_ids: part -> (N, D) / (N, C) / (N,), with "train" (fit), every other part is scored
    (val too: nothing is tuned on it, checkpoint selection reads it). one logistic regression per label on embeddings
    standardized with the train statistics, regularized as sklearn's LogisticRegression(C=c). returns the report (per
    scored part: AUROC / AUPRC per label and macro, with 95% patient-bootstrap intervals, each part's resamples drawn
    from its own generator seeded with seed) and scored part -> (N, C) logits. on the CPU, as ProtoSSL's
    """
    x_train = embeddings["train"].float().cpu()
    mean, std = x_train.mean(0), x_train.std(0).clamp(min=1e-6)
    z = {p: (x.float().cpu() - mean) / std for p, x in embeddings.items()}
    y_train = labels["train"].cpu()
    # sklearn minimizes C * (summed log loss) + |w|^2 / 2 per label; fit_probe minimizes the mean over the n_labels of
    # each label's mean log loss + l2 / 2 * |w|^2, the same optimum with l2 = 1 / (n_labels * C * known images)
    n_known = (y_train != UNKNOWN_LABEL).sum(0).clamp(min=1).float()
    w, b = fit_probe(z["train"], y_train, 1 / (y_train.shape[1] * c * n_known))
    report = {"C": c, "parts": {}}
    out = {}
    for part in embeddings:
        if part == "train":
            continue
        # per part, so adding a part leaves the others' intervals as they were
        gen = torch.Generator().manual_seed(seed)
        out[part] = logits = z[part] @ w + b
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
    return report, out


def _ci_or_none(x: torch.Tensor) -> list[float] | None:
    # a label with no positives in the part has no interval
    return None if x.isnan().all() else _interval(x)
