# the learn-prototype-assignments stage of ProtoSSL's pipeline (assignment strategy ilp_effect_size), ported from ProtoSSL's ECG pipeline (protossl/models/helpers/
# _prototype_ilp_assigner.py build_association_matrix + solve_assignment_ilp, the "ilp_effect_size" strategy with one
# label per prototype): a robust effect size per (prototype, label) on the downstream training images, then the
# assignment of n prototypes per label that maximizes the summed effect size

from typing import NamedTuple

import numpy as np
import torch

from ..models import VisionTransformer
from ..prototypes import PrototypeBank
from ..supproto import SupProto

# ProtoSSL's settings for ilp_effect_size (PrototypeAssigner.solve_linear_assignment)
TRIM = 0.10
N_NEG_REPEATS = 10
MIN_POSITIVES = 1
EPS = 1e-6
# robust_std winsorizes at these quantiles
WINSOR = (0.01, 0.99)


class Assignment(NamedTuple):
    # ProtoSSL's PrototypeILPAssignmentResult names
    selected_indices_by_class: torch.Tensor  # (C, K) source prototype ids per label, ascending within a label
    association_matrix: torch.Tensor  # (P, C) effect sizes, nan for labels without positives or negatives
    valid_class_mask: torch.Tensor  # (C,) labels with enough positives and a negative
    n_positive: torch.Tensor  # (C,) training images positive for the label
    n_negative: torch.Tensor  # (C,) training images negative for the label (unknown labels are neither)


def _quantile_sorted(x: torch.Tensor, q: float) -> torch.Tensor:
    # numpy's default (linear) quantile along the last dim of an ascending-sorted x, (..., n) -> (...,)
    pos = q * (x.shape[-1] - 1)
    lo = int(np.floor(pos))
    hi = min(lo + 1, x.shape[-1] - 1)
    return x[..., lo] + (pos - lo) * (x[..., hi] - x[..., lo])


def trimmed_mean_and_robust_std(x: torch.Tensor, trim: float = TRIM) -> tuple[torch.Tensor, torch.Tensor]:
    """
    (..., n) -> (...,) ProtoSSL's trimmed_mean (drop int(trim * n) values at each end, the plain mean when that would
    leave nothing) and robust_std (std, ddof 1, after winsorizing at the 1% / 99% quantiles; 0 for n < 2)
    """
    n = x.shape[-1]
    s = x.sort(dim=-1).values
    k = int(trim * n)
    mean = s.mean(dim=-1) if 2 * k >= n else s[..., k : n - k].mean(dim=-1)
    if n < 2:
        return mean, torch.zeros_like(mean)
    lo, hi = _quantile_sorted(s, WINSOR[0]), _quantile_sorted(s, WINSOR[1])
    std = s.clamp(min=lo[..., None], max=hi[..., None]).std(dim=-1, correction=1)
    return mean, std


@torch.no_grad()
def association_matrix(
    activations: torch.Tensor,
    labels: torch.Tensor,
    *,  # enforce kwargs
    trim: float = TRIM,
    n_neg_repeats: int = N_NEG_REPEATS,
    min_positives: int = MIN_POSITIVES,
    eps: float = EPS,
    seed: int = 0,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    activations (N, P), labels (N, C) in {0, 1, UNKNOWN_LABEL} -> (P, C) effect sizes and (C,) valid-label mask.
    M[p, c] = (mu_pos - mu_neg) / (sigma + eps): trimmed means of the prototype's activations on the label's positive
    and negative images, sigma the root mean square of their robust stds. as ProtoSSL, the negatives are a fresh
    sample of as many negatives as positives (without replacement) per prototype and repeat, averaged over
    n_neg_repeats; all negatives when there are no more of them than positives. images with an unknown label are
    left out of that label. a label is valid with at least min_positives positives and one negative (its column is
    nan otherwise). computed in float64 on the activations' device, chunk_size prototypes at a time
    """
    a = activations.double()
    device = a.device
    n_prototypes, n_labels = a.shape[1], labels.shape[1]
    out = torch.full((n_prototypes, n_labels), float("nan"), dtype=torch.float64, device=device)
    valid = torch.zeros(n_labels, dtype=torch.bool)
    gen = torch.Generator(device=device).manual_seed(seed)
    labels = labels.to(device)
    for c in range(n_labels):
        pos, neg = a[labels[:, c] == 1], a[labels[:, c] == 0]
        n_pos, n_neg = pos.shape[0], neg.shape[0]
        if n_pos < min_positives or n_neg == 0:
            continue
        valid[c] = True
        n_sample = min(n_pos, n_neg)
        for start in range(0, n_prototypes, chunk_size):
            protos = torch.arange(start, min(start + chunk_size, n_prototypes), device=device)
            mu_pos, s_pos = trimmed_mean_and_robust_std(pos[:, protos].T, trim)
            if n_neg > n_sample:
                mu_neg = torch.zeros_like(mu_pos)
                s_neg = torch.zeros_like(s_pos)
                for _ in range(n_neg_repeats):
                    rows = torch.rand(len(protos), n_neg, generator=gen, device=device).argsort(dim=1)[:, :n_sample]
                    mu, s = trimmed_mean_and_robust_std(neg[rows, protos[:, None]], trim)
                    mu_neg += mu
                    s_neg += s
                mu_neg /= n_neg_repeats
                s_neg /= n_neg_repeats
            else:
                # every repeat would see the same negatives
                mu_neg, s_neg = trimmed_mean_and_robust_std(neg[:, protos].T, trim)
            sigma = ((s_pos**2 + s_neg**2) / 2).sqrt()
            out[protos, c] = (mu_pos - mu_neg) / (sigma + eps)
    return out.cpu(), valid


def solve_assignment(association: torch.Tensor, n_per_label: int) -> torch.Tensor:
    """
    (P, C) effect sizes -> (C, K) prototype ids, K = n_per_label: exactly K prototypes per label, each prototype to
    at most one label, maximizing the summed effect size (ProtoSSL's ilp_effect_size with one label per prototype, a
    rectangular linear assignment of prototypes to C * K label slots)
    """
    from scipy.optimize import linear_sum_assignment  # the downstream extra

    n_prototypes, n_labels = association.shape
    if n_per_label <= 0:
        raise ValueError("n_per_label must be positive")
    if association.isnan().any():
        bad = association.isnan().any(dim=0).nonzero().squeeze(1).tolist()
        raise ValueError(f"labels {bad} have no effect sizes (too few positives or no negatives)")
    if n_prototypes < n_labels * n_per_label:
        raise ValueError(f"{n_prototypes} prototypes can't fill {n_labels} labels x {n_per_label}")
    slot_label = np.repeat(np.arange(n_labels), n_per_label)
    rows, cols = linear_sum_assignment(association.double().numpy()[:, slot_label], maximize=True)
    if len(cols) != n_labels * n_per_label:
        raise RuntimeError(f"assignment filled {len(cols)} of {n_labels * n_per_label} slots")
    by_label = [sorted(int(p) for p, s in zip(rows, cols) if slot_label[s] == c) for c in range(n_labels)]
    return torch.tensor(by_label, dtype=torch.long)


def assign_prototypes(
    activations: torch.Tensor, labels: torch.Tensor, n_per_label: int, *, seed: int = 0, **kwargs
) -> Assignment:
    """
    the effect sizes of every prototype on the downstream training images, then the n_per_label best-assigned
    prototypes per label. kwargs go to association_matrix
    """
    association, valid = association_matrix(activations, labels, seed=seed, **kwargs)
    labels = labels.cpu()
    return Assignment(
        selected_indices_by_class=solve_assignment(association, n_per_label),
        association_matrix=association,
        valid_class_mask=valid,
        n_positive=(labels == 1).sum(dim=0),
        n_negative=(labels == 0).sum(dim=0),
    )


@torch.no_grad()
def assigned_supproto(
    backbone: VisionTransformer, bank: PrototypeBank, indices: torch.Tensor, chunk_size: int | None = None
) -> SupProto:
    """
    a SupProto whose label l owns the source bank's prototypes indices[l] (C, K), in that order (ProtoSSL's
    PrototypeAssigner.convert_to_proto_classifier), matched as the source bank (its tie_tolerance). shares the
    backbone; its last layer is ProtoViT's class connections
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
