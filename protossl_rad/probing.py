"""Logistic-regression probes on frozen features and their scoring, shared by the linear probe and the downstream
evaluation: AUROC / average precision over known labels, the L2-regularized probe fit, and patient-level bootstrap
resampling."""

import torch
import torch.nn.functional as F

from .defines import UNKNOWN_LABEL

# tools/linear_probe's L2 weights, picked by validation macro AUROC
L2_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    (N, C) scores and (N, C) labels in {0, 1, UNKNOWN_LABEL} -> (C,) AUROC over the known labels (Mann-Whitney with
    tied scores sharing their average rank), nan for a label without both classes
    """
    out = torch.full((scores.shape[1],), float("nan"), dtype=torch.float64, device=scores.device)
    for c in range(scores.shape[1]):
        known = labels[:, c] != UNKNOWN_LABEL
        s, y = scores[known, c].double(), labels[known, c] == 1
        n_pos, n_neg = int(y.sum()), int((~y).sum())
        if n_pos == 0 or n_neg == 0:
            continue
        values, inverse, counts = torch.unique(s, return_inverse=True, return_counts=True)
        ends = counts.cumsum(0).double()
        ranks = (ends - (counts.double() - 1) / 2)[inverse]  # 1-based average ranks
        out[c] = (ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return out


def average_precision(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    (N, C) scores and (N, C) labels in {0, 1, UNKNOWN_LABEL} -> (C,) average precision over the known labels
    (sklearn's average_precision_score: sum over distinct score thresholds of the recall step times the precision,
    tied scores entering together), nan for a label without positives
    """
    out = torch.full((scores.shape[1],), float("nan"), dtype=torch.float64, device=scores.device)
    for c in range(scores.shape[1]):
        known = labels[:, c] != UNKNOWN_LABEL
        s, y = scores[known, c].double(), (labels[known, c] == 1).double()
        n_pos = float(y.sum())
        if n_pos == 0:
            continue
        order = s.argsort(descending=True)
        s, y = s[order], y[order]
        # the last position of each run of tied scores
        last = torch.cat([s[1:] != s[:-1], torch.ones(1, dtype=torch.bool, device=s.device)])
        tp = y.cumsum(0)[last]
        seen = (torch.arange(len(s), device=s.device) + 1).double()[last]
        recall_step = torch.diff(tp, prepend=tp.new_zeros(1)) / n_pos
        out[c] = (recall_step * tp / seen).sum()
    return out


def _masked_bce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    # mean over labels of the mean BCE over each label's known entries, so rare labels aren't drowned out
    known = (labels != UNKNOWN_LABEL).float()
    bce = F.binary_cross_entropy_with_logits(logits, labels.clamp(min=0).float(), weight=known, reduction="none")
    return (bce.sum(0) / known.sum(0).clamp(min=1)).mean()


def fit_probe(
    x: torch.Tensor, labels: torch.Tensor, l2: float | torch.Tensor, max_iter: int = 500
) -> tuple[torch.Tensor, ...]:
    """
    (N, D) standardized features, (N, C) labels, L2 weight (scalar or (C,) per label) -> weight (D, C), bias (C,) of
    the L2-regularized logistic regression (convex, so full-batch L-BFGS from zero converges to the same optimum every
    time)
    """
    w = torch.zeros(x.shape[1], labels.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(labels.shape[1], device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, b], lr=1, max_iter=max_iter, history_size=20, tolerance_grad=1e-6, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        loss = _masked_bce(x @ w + b, labels) + (l2 / 2 * w.pow(2)).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def _patient_index(source_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # CSR layout of images by patient: (image order sorted by patient, start, count) per patient
    order = source_ids.argsort(stable=True)
    _, counts = torch.unique_consecutive(source_ids[order], return_counts=True)
    starts = counts.cumsum(0) - counts
    return order, starts, counts


def patient_resample(order, starts, counts, pick: torch.Tensor) -> torch.Tensor:
    # image indices of the picked patients (with repeats), from the `_patient_index` layout
    n = counts[pick]
    offsets = torch.arange(int(n.sum()), device=pick.device) - (n.cumsum(0) - n).repeat_interleave(n)
    return order[starts[pick].repeat_interleave(n) + offsets]


def _interval(x: torch.Tensor) -> list[float]:
    q = torch.quantile(x[~x.isnan()], torch.tensor([0.025, 0.975], dtype=x.dtype))
    return [float(q[0]), float(q[1])]
