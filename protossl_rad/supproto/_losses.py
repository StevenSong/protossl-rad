from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..prototypes import GreedyMatch
from ._model import SupProto


@dataclass(frozen=True)
class LossWeights:
    # ProtoViT's coefs (settings.py). clst is negative: the cluster term is a similarity to maximize
    crs_ent: float = 1.0
    clst: float = -0.8
    sep: float = 0.1
    l1: float = 1e-2
    orth: float = 1e-3
    coh: float = 3e-3
    # ProtoSSL MCR's subprototype cap (dinov2-protossl proto.separation_loss_weight), on the loss summed over
    # prototypes as coh. only applies when supproto_losses gets a subprototype_max_cos
    subproto_sep: float = 3e-3


def multilabel_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, pos_weight: torch.Tensor | None = None
) -> torch.Tensor:
    """
    logits (B, L, 2), binary labels (B, L) -> mean over labels of each label's 2-way cross entropy, each with
    F.cross_entropy's weighted-mean reduction under class weights [1, pos_weight[l]] (ProtoSSL's binary-multilabel)
    """
    nll = -logits.log_softmax(dim=-1).gather(-1, labels[..., None]).squeeze(-1)  # (B, L)
    if pos_weight is None:
        return nll.mean()
    weight = torch.where(labels == 1, pos_weight.to(nll.dtype)[None], torch.ones_like(nll))
    return ((weight * nll).sum(0) / weight.sum(0)).mean()


def cluster_separation(
    similarities: torch.Tensor, labels: torch.Tensor, prototype_labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    ProtoViT's cluster and separation terms made multi-label: per image, the best single subprototype similarity
    over the prototypes of its positive labels (cluster) or of its negative labels (separation), averaged over the
    images that have any. masked with -inf, not ProtoViT's multiply-by-0, which floors both terms at 0.
    similarities (B, P, K), binary labels (B, L), prototype_labels (P,)
    """
    best = similarities.max(dim=-1).values  # (B, P)
    positive = labels[:, prototype_labels].bool()  # (B, P)

    def masked_mean_max(mask: torch.Tensor) -> torch.Tensor:
        rows = mask.any(dim=1)
        if not rows.any():
            return best.sum() * 0  # keeps the graph (DDP) without contributing
        return best[rows].masked_fill(~mask[rows], float("-inf")).max(dim=1).values.mean()

    return masked_mean_max(positive), masked_mean_max(~positive)


def orthogonality(prototypes: torch.Tensor, n_labels: int) -> torch.Tensor:
    """
    ProtoViT's within-class orthogonality (TesNet-style): each prototype is its K unit subprototypes concatenated,
    and the entrywise L1 norm of each class's Gram matrix off its diagonal is summed over classes. ProtoViT
    subtracts the identity from a Gram matrix whose diagonal is K, a constant (K - 1) * P with no gradient,
    left out here. prototypes (P, K, D), contiguous per class
    """
    flat = F.normalize(prototypes.float(), dim=-1).reshape(n_labels, -1, prototypes.shape[1] * prototypes.shape[2])
    gram = flat @ flat.transpose(1, 2)  # (L, P / L, P / L)
    off_diagonal = 1 - torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
    return (gram * off_diagonal).abs().sum()


def supproto_losses(
    model: SupProto,
    logits: torch.Tensor,
    match: GreedyMatch,
    labels: torch.Tensor,
    *,  # enforce kwargs
    weights: LossWeights = LossWeights(),
    pos_weight: torch.Tensor | None = None,
    subprototype_max_cos: float | None = None,
    coherence_margin: float = 0.0,
) -> dict[str, torch.Tensor]:
    """
    ProtoViT's training loss terms, each already multiplied by its weight (the loss is their sum). binary labels
    (B, L), uncertain / unknown labels must already be binarized. the last-layer stage gets gradient only from
    crs_ent and l1, as in ProtoViT. with subprototype_max_cos, also subproto_sep: PrototypeBank.separation_loss, the
    cap on the cosine between two subprototypes of a prototype that ProtoSSL MCR's bank trains with.
    coherence_margin hinges coh (PrototypeBank.coherence_loss), 0 = ProtoViT's
    """
    if not ((labels == 0) | (labels == 1)).all():
        raise ValueError("SupProto needs binary labels")
    labels = labels.long()
    clst, sep = cluster_separation(match.similarities, labels, model.prototype_labels)
    l1 = (model.last_layer.weight * model.wrong_class_mask()).abs().sum()
    terms = {
        "crs_ent": weights.crs_ent * multilabel_cross_entropy(logits, labels, pos_weight),
        "clst": weights.clst * clst,
        "sep": weights.sep * sep,
        "l1": weights.l1 * l1,
        "orth": weights.orth * orthogonality(model.bank.prototypes, model.n_labels),
        "coh": weights.coh * model.bank.coherence_loss(coherence_margin),
    }
    if subprototype_max_cos is not None:
        terms["subproto_sep"] = weights.subproto_sep * model.bank.separation_loss(subprototype_max_cos)
    return terms
