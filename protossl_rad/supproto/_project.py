# ProtoViT's push, called projection as in ProtoSSL's pipeline (its project-prototypes-supervised stage): each
# prototype becomes the tokens of its best-matching patches in a training image positive for its label
import itertools
from collections.abc import Iterable
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch.utils.data import Dataset

from ..prototypes import GreedyMatch, PrototypeBank
from ._model import SupProto

# a projected bank's greedy_match tie tolerance: a projected prototype's subprototypes have cosine 1 to their source patches
# up to numerical noise, far below the gaps between genuinely different candidates
TIE_TOLERANCE = 1e-4


class ProjectionCandidates(NamedTuple):
    # the best image seen so far per prototype, among images positive for the prototype's label
    activations: torch.Tensor  # (P,) its activation, -inf if none seen
    tokens: torch.Tensor  # (P, K, D) its raw (unnormalized) tokens at the matched patches, by subprototype id
    indices: torch.Tensor  # (P,) its dataset index, -1 if none seen
    patches: torch.Tensor  # (P, K) its matched patches, by subprototype id


class WithIndex(Dataset):
    # adds the item's index to a dict-returning dataset, so projection can record which image each prototype came from
    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)  # type: ignore[arg-type]

    def __getitem__(self, i: int) -> dict:
        return {**self.dataset[i], "index": i}


def empty_candidates(n_prototypes: int, n_subprototypes: int, dim: int, device: torch.device) -> ProjectionCandidates:
    return ProjectionCandidates(
        activations=torch.full((n_prototypes,), float("-inf"), device=device),
        tokens=torch.zeros(n_prototypes, n_subprototypes, dim, device=device),
        indices=torch.full((n_prototypes,), -1, dtype=torch.long, device=device),
        patches=torch.zeros(n_prototypes, n_subprototypes, dtype=torch.long, device=device),
    )


def _pick(old: ProjectionCandidates, new: ProjectionCandidates) -> ProjectionCandidates:
    # strict improvement, so the earlier candidate wins ties (as ProtoViT's push)
    better = new.activations > old.activations
    return ProjectionCandidates(
        activations=torch.where(better, new.activations, old.activations),
        tokens=torch.where(better[:, None, None], new.tokens, old.tokens),
        indices=torch.where(better, new.indices, old.indices),
        patches=torch.where(better[:, None], new.patches, old.patches),
    )


@torch.no_grad()
def update_candidates(
    candidates: ProjectionCandidates,
    tokens: torch.Tensor,
    match: GreedyMatch,
    labels: torch.Tensor,
    indices: torch.Tensor,
    prototype_labels: torch.Tensor,
) -> ProjectionCandidates:
    """
    ProtoViT's class-specific push (projection) search over one batch: tokens (B, N, D) raw, match = bank(tokens), labels
    (B, L) in {0, 1, UNKNOWN_LABEL}, dataset indices (B,). a prototype only considers images positive for its label
    """
    positive = labels[:, prototype_labels] == 1  # (B, P), unknown labels (UNKNOWN_LABEL) aren't positive
    act = match.activations.float().masked_fill(~positive, float("-inf"))
    best_act, best_row = act.max(dim=0)  # (P,), the first row on ties
    proto = torch.arange(act.shape[1], device=act.device)
    patches = match.patches[best_row, proto]  # (P, K)
    batch = ProjectionCandidates(
        activations=best_act,
        tokens=tokens[best_row[:, None], patches].float(),
        indices=torch.where(best_act > float("-inf"), indices.to(act.device)[best_row], -1),
        patches=patches,
    )
    return _pick(candidates, batch)


def merge_candidates(parts: Iterable[ProjectionCandidates]) -> ProjectionCandidates:
    # the best candidate per prototype over the parts (e.g. ranks), the first part winning ties
    parts = iter(parts)
    out = next(parts)
    for part in parts:
        out = _pick(out, part)
    return out


def all_gather_candidates(candidates: ProjectionCandidates) -> ProjectionCandidates:
    # merge every rank's candidates (DDP: each rank searched its own shard), identical on every rank afterwards
    if not (dist.is_available() and dist.is_initialized()):
        return candidates
    world = dist.get_world_size()
    gathered = []
    for t in candidates:
        bufs = [torch.empty_like(t) for _ in range(world)]
        dist.all_gather(bufs, t.contiguous())
        gathered.append(bufs)
    return merge_candidates(ProjectionCandidates(*fields) for fields in zip(*gathered))


def chain_order(patches: torch.Tensor, width: int, radius: int) -> torch.Tensor:
    """
    (P, K) flat patch indices (row-major, grid width `width`) per subprototype -> (P, K) the first ordering, in
    lexicographic order of the permutations, whose consecutive patches are within `radius` of each other (Chebyshev),
    i.e. one greedy_match could select them in. every greedy match has one, its own selection order
    """
    perms = torch.tensor(list(itertools.permutations(range(patches.shape[1]))), device=patches.device)  # (M, K)
    ordered = patches[:, perms]  # (P, M, K)
    rows, cols = ordered // width, ordered % width
    step = torch.maximum((rows[..., 1:] - rows[..., :-1]).abs(), (cols[..., 1:] - cols[..., :-1]).abs())
    chain = (step <= radius).all(dim=-1)  # (P, M)
    if not chain.any(dim=-1).all():
        raise ValueError("matched patches that no greedy match could select")
    return perms[chain.int().argmax(dim=-1)]


def chain_ordered(candidates: ProjectionCandidates, order: torch.Tensor) -> ProjectionCandidates:
    # renumber each prototype's subprototypes: new subprototype j is old subprototype order[p, j]
    return candidates._replace(
        tokens=candidates.tokens.gather(1, order[..., None].expand_as(candidates.tokens)),
        patches=candidates.patches.gather(1, order),
    )


@torch.no_grad()
def apply_projection(bank: PrototypeBank, candidates: ProjectionCandidates) -> torch.Tensor:
    """
    replace each prototype's subprototypes with the raw tokens they matched in its best image (ProtoViT copies the
    unnormalized features; the bank normalizes on use). prototypes without any positive image keep their latent
    vectors. returns the (P,) mask of projected prototypes
    """
    found = candidates.indices >= 0
    bank.prototypes[found] = candidates.tokens[found].to(bank.prototypes.dtype)
    return found


@torch.no_grad()
def project_prototypes(
    model: SupProto,
    batches: Iterable[dict],
    autocast_dtype: torch.dtype | None = None,
    tie_tolerance: float | None = TIE_TOLERANCE,
) -> tuple[ProjectionCandidates, torch.Tensor]:
    """
    projection over batches of {"image", "label", "index"} (un-augmented images; under DDP each rank passes its own shard),
    then gathered over ranks and applied to model.bank. returns the candidates (provenance for visualization) and
    the projected mask. autocast_dtype: run the backbone under autocast at this dtype; the tokens are matched and
    copied in float32 either way, so the projected prototypes are the tokens at full precision.
    each prototype's subprototypes are renumbered along their patch chain (chain_order; the activation and the bank
    losses don't depend on the numbering) and the bank then matches with tie_tolerance, so a projected prototype matches
    its source patches again (see greedy_match). the matching during the search itself is the bank's own
    """
    device = model.prototype_labels.device
    bank = model.bank
    candidates = empty_candidates(bank.n_prototypes, bank.n_subprototypes, bank.dim, device)
    grid = None
    for batch in batches:
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=autocast_dtype or torch.float32, enabled=autocast_dtype is not None):
            tokens = model.tokens(images)
        tokens = tokens.float()
        grid = model.grid_size(images)
        match = bank(tokens, grid)
        candidates = update_candidates(
            candidates, tokens, match, batch["label"].to(device), batch["index"], model.prototype_labels
        )
    if grid is None:
        raise ValueError("projection got no images")
    candidates = all_gather_candidates(candidates)
    candidates = chain_ordered(candidates, chain_order(candidates.patches, grid[1], bank.radius))
    projected = apply_projection(bank, candidates)
    bank.tie_tolerance = tie_tolerance
    return candidates, projected
