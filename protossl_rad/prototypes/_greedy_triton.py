# the greedy steps of _select fused into one Triton kernel (CUDA only). the unfused steps gather a (Q, P, W, K)
# candidate tensor and argmax over its last W * K entries per step; PyTorch's reduction is slow on such a short inner
# dimension, and with one query per masked patch (iBOT, Q ~ 16k) those steps were ~30% of a training step. here each
# lane walks one (query, prototype) chain in registers and reads only its candidates. the result is identical:
# candidates are scanned in the same (window cell, subprototype) order and a strict > keeps the first maximum, as
# argmax does
import torch
import triton
import triton.language as tl

_BLOCK_P = 64


@triton.jit
def _greedy_steps_kernel(
    sims_ptr,  # (B, N, P, K) contiguous
    rows_ptr,  # (Q,) int64
    anchors_ptr,  # (Q,) int64, read when ANCHORED
    first_patch_ptr,  # (Q, P) int64, read unless ANCHORED
    first_sub_ptr,  # (Q, P) int64, read unless ANCHORED
    neighbors_ptr,  # (N, W) int64
    valid_ptr,  # (N, W) uint8
    patches_ptr,  # (Q, P, K) int64 out, selection order
    subs_ptr,  # (Q, P, K) int64 out, selection order
    n_patches,
    n_protos,
    n_win,
    N_SUB: tl.constexpr,
    K_POW2: tl.constexpr,
    ANCHORED: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    q = tl.program_id(0).to(tl.int64)
    p = tl.program_id(1).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
    lane = p < n_protos
    row = tl.load(rows_ptr + q)
    out = (q * n_protos + p) * N_SUB
    neg_inf = float("-inf")

    # step 1: given (image-level, its search is a max over all patches), or the best subprototype at the anchor
    if ANCHORED:
        patch = tl.load(anchors_ptr + q) + tl.zeros([BLOCK_P], dtype=tl.int64)
        base = ((row * n_patches + patch) * n_protos + p) * N_SUB
        best = tl.full([BLOCK_P], neg_inf, dtype=tl.float32)
        sub = tl.zeros([BLOCK_P], dtype=tl.int64)
        for k in tl.static_range(N_SUB):
            v = tl.load(sims_ptr + base + k, mask=lane, other=neg_inf).to(tl.float32)
            take = v > best
            best = tl.where(take, v, best)
            sub = tl.where(take, k, sub)
    else:
        patch = tl.load(first_patch_ptr + q * n_protos + p, mask=lane, other=0)
        sub = tl.load(first_sub_ptr + q * n_protos + p, mask=lane, other=0)
    tl.store(patches_ptr + out, patch, mask=lane)
    tl.store(subs_ptr + out, sub, mask=lane)

    cols = tl.arange(0, K_POW2)[None, :]
    chosen = tl.where(cols == 0, patch[:, None], -1)  # (BLOCK_P, K_POW2) patches selected so far, -1 = none
    used = (tl.zeros([BLOCK_P], dtype=tl.int64) + 1) << sub  # bitmask of used subprototypes

    # later steps: the best unused subprototype on a free in-grid patch of the window around the last patch
    for step in tl.static_range(1, N_SUB):
        best = tl.full([BLOCK_P], neg_inf, dtype=tl.float32)
        # argmax over all -inf candidates returns flat index 0: window cell 0, subprototype 0
        next_patch = tl.load(neighbors_ptr + patch * n_win, mask=lane, other=0)
        next_sub = tl.zeros([BLOCK_P], dtype=tl.int64)
        # a runtime loop over the window: unrolled, a large K x window (e.g. 9 x 25) takes minutes to compile
        for c in range(0, n_win):
            cell = tl.load(neighbors_ptr + patch * n_win + c, mask=lane, other=0)
            free = tl.load(valid_ptr + patch * n_win + c, mask=lane, other=0) != 0
            free = free & (tl.sum((chosen == cell[:, None]).to(tl.int32), axis=1) == 0)
            base = ((row * n_patches + cell) * n_protos + p) * N_SUB
            for k in tl.static_range(N_SUB):
                v = tl.load(sims_ptr + base + k, mask=lane & free, other=neg_inf).to(tl.float32)
                v = tl.where(((used >> k) & 1) != 0, neg_inf, v)
                take = v > best
                best = tl.where(take, v, best)
                next_patch = tl.where(take, cell, next_patch)
                next_sub = tl.where(take, k, next_sub)
        patch = next_patch
        sub = next_sub
        tl.store(patches_ptr + out + step, patch, mask=lane)
        tl.store(subs_ptr + out + step, sub, mask=lane)
        chosen = tl.where(cols == step, patch[:, None], chosen)
        used = used | ((tl.zeros([BLOCK_P], dtype=tl.int64) + 1) << sub)


def greedy_steps(
    sims: torch.Tensor,
    rows: torch.Tensor,
    anchors: torch.Tensor | None,
    first_patch: torch.Tensor | None,
    first_sub: torch.Tensor | None,
    neighbors: torch.Tensor,
    neighbors_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    _select's matching without a tie tolerance, on CUDA. sims (B, N, P, K); with anchors (Q,) step 1 takes the best
    subprototype at each anchor, else first_patch / first_sub (Q, P) are step 1. returns (Q, P, K) patch and
    subprototype indices (int64) in selection order
    """
    n_queries = rows.shape[0]
    _, n_patches, n_protos, n_sub = sims.shape
    sims = sims.contiguous()
    rows = rows.to(torch.int64).contiguous()
    anchored = anchors is not None
    if anchored:
        anchors = anchors.to(torch.int64).contiguous()
        first_patch = first_sub = rows  # unread
    else:
        first_patch = first_patch.to(torch.int64).contiguous()
        first_sub = first_sub.to(torch.int64).contiguous()
        anchors = rows  # unread
    patches = torch.empty(n_queries, n_protos, n_sub, dtype=torch.int64, device=sims.device)
    subs = torch.empty_like(patches)
    if n_queries == 0 or n_protos == 0:
        return patches, subs
    grid = (n_queries, triton.cdiv(n_protos, _BLOCK_P))
    with torch.cuda.device(sims.device):
        _greedy_steps_kernel[grid](
            sims,
            rows,
            anchors,
            first_patch,
            first_sub,
            neighbors.to(torch.int64).contiguous(),
            neighbors_valid.to(torch.uint8).contiguous(),
            patches,
            subs,
            n_patches,
            n_protos,
            neighbors.shape[1],
            N_SUB=n_sub,
            K_POW2=triton.next_power_of_2(n_sub),
            ANCHORED=anchored,
            BLOCK_P=_BLOCK_P,
        )
    return patches, subs
