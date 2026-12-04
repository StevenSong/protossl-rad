import pytest
import torch
import torch.nn.functional as F

from protossl_rad.models import VisionTransformer
from protossl_rad.supproto import (
    LossWeights,
    SupProto,
    WithIndex,
    cluster_separation,
    multilabel_cross_entropy,
    orthogonality,
    param_groups,
    project_prototypes,
    supproto_losses,
)
from protossl_rad.supproto._project import (
    TIE_TOLERANCE,
    chain_order,
    empty_candidates,
    merge_candidates,
    update_candidates,
)

VIT = {"img_size": 56, "patch_size": 14, "embed_dim": 32, "depth": 2, "num_heads": 4, "layerscale": 1e-5}
N_LABELS, PPL, K = 3, 2, 4


def make_model(seed=0, **kwargs):
    torch.manual_seed(seed)
    vit = VisionTransformer(**VIT)
    with torch.no_grad():
        for t in [*vit.parameters(), *vit.buffers()]:
            t.add_(0.1 * torch.randn_like(t))
    return SupProto(backbone=vit, n_labels=N_LABELS, n_prototypes_per_label=PPL, n_subprototypes=K, **kwargs).eval()


def random_labels(b, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return (torch.rand(b, N_LABELS, generator=gen) < 0.4).long()


# ---------------------------------------------------------------------------------------------------------------------
# references
# ---------------------------------------------------------------------------------------------------------------------


def protovit_orth_cost(prototype_vectors, num_classes):
    # port of ProtoViT train_and_test.py orth_cost, prototype_vectors in ProtoViT's (P, D, K) layout
    prototype_normalized = F.normalize(prototype_vectors, p=2, dim=1)
    cur_basis_matrix = torch.squeeze(prototype_normalized)
    subspace_basis_matrix = cur_basis_matrix.reshape(num_classes, prototype_vectors.shape[0] // num_classes, -1)
    subspace_basis_matrix_T = torch.transpose(subspace_basis_matrix, 1, 2)
    orth_operator = torch.matmul(subspace_basis_matrix, subspace_basis_matrix_T)
    I_operator = torch.eye(subspace_basis_matrix.size(1), subspace_basis_matrix.size(1))
    difference_value = orth_operator - I_operator
    return torch.sum(torch.relu(torch.norm(difference_value, p=1, dim=[1, 2]) - 0))


def protovit_cluster_separation(values, prototype_class_identity, label):
    # port of ProtoViT train_and_test.py cluster / separation cost (class_specific, clst_k=1, sum_cls=False),
    # single-label: values (B, P, K), prototype_class_identity (P, C), label (B,)
    prototypes_of_correct_class = torch.t(prototype_class_identity[:, label]).unsqueeze(-1)
    prototypes_of_wrong_class = (1 - prototypes_of_correct_class.squeeze(-1)).unsqueeze(-1)
    correct, _ = torch.max(values * prototypes_of_correct_class, dim=2)
    correct, _ = torch.max(correct, dim=1)
    incorrect, _ = torch.max(values * prototypes_of_wrong_class, dim=2)
    incorrect, _ = torch.max(incorrect, dim=1)
    return correct.mean(), incorrect.mean()


# ---------------------------------------------------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------------------------------------------------


def test_last_layer_init():
    model = make_model()
    w = model.last_layer.weight
    assert w.shape == (2 * N_LABELS, N_LABELS * PPL)
    assert (w[0::2] == 0).all()
    for l in range(N_LABELS):
        own = slice(l * PPL, (l + 1) * PPL)
        assert (w[2 * l + 1, own] == 1).all()
        rest = torch.ones(N_LABELS * PPL, dtype=torch.bool)
        rest[own] = False
        assert (w[2 * l + 1, rest] == -0.5).all()
    # both logits of a label count connections from other labels' prototypes as wrong
    assert torch.equal(model.wrong_class_mask(), (w[1::2] == -0.5).repeat_interleave(2, dim=0))


@torch.no_grad()
def test_forward_shapes_and_logits():
    model = make_model()
    images = torch.randn(2, 3, 56, 70)
    logits, match = model(images)
    assert logits.shape == (2, N_LABELS, 2)
    assert match.activations.shape == (2, N_LABELS * PPL)
    assert match.patches.max() < 4 * 5
    # positive logit = own prototypes' activations - 0.5 * the rest, negative logit = 0 at init
    act = match.activations
    for l in range(N_LABELS):
        own = act[:, l * PPL : (l + 1) * PPL].sum(1)
        torch.testing.assert_close(logits[:, l, 1], own - 0.5 * (act.sum(1) - own))
    assert (logits[..., 0] == 0).all()


def test_stages_and_param_groups():
    model = make_model()
    n_backbone = sum(1 for _ in model.backbone.parameters())
    for stage in ("warm", "joint"):
        model.set_stage(stage)
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert model.bank.prototypes.requires_grad and not model.last_layer.weight.requires_grad
        groups = param_groups(model, stage)
        assert [g["name"] for g in groups] == ["backbone", "prototypes"]
        assert len(groups[0]["params"]) == n_backbone and groups[0]["weight_decay"] == 1e-3
    assert param_groups(model, "warm")[0]["lr"] == 1e-7 and param_groups(model, "joint")[0]["lr"] == 5e-5
    model.set_stage("last")
    assert not any(p.requires_grad for p in model.backbone.parameters()) and not model.bank.prototypes.requires_grad
    assert model.last_layer.weight.requires_grad
    (group,) = param_groups(model, "last")
    assert group["name"] == "last_layer" and group["lr"] == 1e-4 and group["params"] == [model.last_layer.weight]
    with pytest.raises(ValueError):
        model.set_stage("slots")


# ---------------------------------------------------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("weighted", [False, True])
def test_multilabel_cross_entropy(weighted):
    torch.manual_seed(0)
    logits = torch.randn(7, N_LABELS, 2)
    labels = random_labels(7)
    pos_weight = torch.tensor([2.0, 0.5, 3.0]) if weighted else None
    ref = torch.stack(
        [
            F.cross_entropy(logits[:, l], labels[:, l], weight=torch.tensor([1.0, pos_weight[l]]) if weighted else None)
            for l in range(N_LABELS)
        ]
    ).mean()
    torch.testing.assert_close(multilabel_cross_entropy(logits, labels, pos_weight), ref)


def test_cluster_separation_brute_force():
    torch.manual_seed(0)
    sims = torch.randn(6, N_LABELS * PPL, K)
    labels = random_labels(6, seed=1)
    labels[0] = 0  # no positives: left out of cluster
    labels[1] = 1  # no negatives: left out of separation
    proto_labels = torch.arange(N_LABELS).repeat_interleave(PPL)
    clst, sep = cluster_separation(sims, labels, proto_labels)
    pos, neg = [], []
    for b in range(6):
        own = labels[b, proto_labels].bool()
        best = sims[b].max(-1).values
        if own.any():
            pos.append(best[own].max())
        if (~own).any():
            neg.append(best[~own].max())
    torch.testing.assert_close(clst, torch.stack(pos).mean())
    torch.testing.assert_close(sep, torch.stack(neg).mean())


def test_cluster_separation_matches_protovit_single_label():
    # with one positive label per image and positive similarities, ProtoViT's 0-masking and our -inf masking agree
    torch.manual_seed(0)
    sims = torch.rand(5, N_LABELS * PPL, K) + 0.01
    target = torch.tensor([0, 2, 1, 1, 0])
    labels = F.one_hot(target, N_LABELS)
    proto_labels = torch.arange(N_LABELS).repeat_interleave(PPL)
    identity = F.one_hot(proto_labels, N_LABELS).float()
    ref = protovit_cluster_separation(sims, identity, target)
    for got, want in zip(cluster_separation(sims, labels, proto_labels), ref):
        torch.testing.assert_close(got, want)


def test_cluster_separation_empty_keeps_graph():
    sims = torch.randn(3, N_LABELS * PPL, K, requires_grad=True)
    proto_labels = torch.arange(N_LABELS).repeat_interleave(PPL)
    clst, _ = cluster_separation(sims, torch.zeros(3, N_LABELS, dtype=torch.long), proto_labels)
    assert clst.item() == 0
    clst.backward()
    assert (sims.grad == 0).all()


def test_orthogonality_matches_protovit():
    torch.manual_seed(0)
    protos = torch.randn(N_LABELS * PPL, K, 16, requires_grad=True)
    ours = orthogonality(protos, N_LABELS)
    ref_input = protos.detach().clone().permute(0, 2, 1).requires_grad_(True)  # ProtoViT's (P, D, K)
    ref = protovit_orth_cost(ref_input, N_LABELS)
    # ProtoViT's diagonal adds the constant |K - 1| per prototype
    torch.testing.assert_close(ours + (K - 1) * N_LABELS * PPL, ref)
    ours.backward()
    ref.backward()
    torch.testing.assert_close(protos.grad, ref_input.grad.permute(0, 2, 1))


def test_supproto_losses():
    model = make_model()
    model.set_stage("joint")
    images = torch.randn(4, 3, 56, 56)
    labels = random_labels(4)
    logits, match = model(images)
    weights = LossWeights()
    losses = supproto_losses(model, logits, match, labels, weights=weights)
    assert set(losses) == {"crs_ent", "clst", "sep", "l1", "orth", "coh"}
    # init: every wrong-class positive-logit entry is -0.5
    n_wrong = N_LABELS * (N_LABELS - 1) * PPL
    torch.testing.assert_close(losses["l1"], torch.tensor(weights.l1 * 0.5 * n_wrong))
    torch.testing.assert_close(losses["coh"], weights.coh * model.bank.coherence_loss())
    sum(losses.values()).backward()
    assert model.bank.prototypes.grad is not None and model.backbone.patch_embed.proj.weight.grad is not None
    assert model.last_layer.weight.grad is None
    with pytest.raises(ValueError):
        supproto_losses(model, logits, match, labels - 1)


def test_supproto_losses_subprototype_cap():
    model = make_model()
    model.set_stage("joint")
    logits, match = model(torch.randn(4, 3, 56, 56))
    labels = random_labels(4)
    # random subprototypes are near orthogonal, a negative cap puts most pairs on the hinge
    losses = supproto_losses(model, logits, match, labels, subprototype_max_cos=-0.05)
    torch.testing.assert_close(losses["subproto_sep"], LossWeights().subproto_sep * model.bank.separation_loss(-0.05))
    assert losses["subproto_sep"] > 0
    losses["subproto_sep"].backward()
    assert model.bank.prototypes.grad.abs().sum() > 0


def test_supproto_losses_coherence_margin():
    model = make_model()
    model.set_stage("joint")
    logits, match = model(torch.randn(4, 3, 56, 56))
    labels = random_labels(4)
    losses = supproto_losses(model, logits, match, labels, coherence_margin=0.3)
    torch.testing.assert_close(losses["coh"], LossWeights().coh * model.bank.coherence_loss(0.3))
    # random subprototypes are near orthogonal (worst distance ~1), so the margin lowers the term
    assert losses["coh"] < supproto_losses(model, logits, match, labels)["coh"]


def test_last_stage_gradients():
    model = make_model()
    model.set_stage("last")
    images = torch.randn(4, 3, 56, 56)
    logits, match = model(images)
    losses = supproto_losses(model, logits, match, random_labels(4))
    sum(losses.values()).backward()
    assert model.last_layer.weight.grad is not None and model.bank.prototypes.grad is None


# ---------------------------------------------------------------------------------------------------------------------
# projection (ProtoViT's push)
# ---------------------------------------------------------------------------------------------------------------------


class ToyImages(torch.utils.data.Dataset):
    def __init__(self, n, seed=0):
        gen = torch.Generator().manual_seed(seed)
        self.images = torch.randn(n, 3, 56, 56, generator=gen)
        self.labels = (torch.rand(n, N_LABELS, generator=gen) < 0.5).long()
        self.labels[:, 0] = 0  # label 0 has no positives, its prototypes keep their latent vectors

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return {"image": self.images[i], "label": self.labels[i]}


@torch.no_grad()
def test_projection_brute_force():
    model = make_model()
    data = ToyImages(9)
    before = model.bank.prototypes.clone()
    proto_labels = model.prototype_labels
    tokens = model.tokens(data.images)
    match = model.bank(tokens, (4, 4))
    loader = torch.utils.data.DataLoader(WithIndex(data), batch_size=4)
    candidates, projected = project_prototypes(model, loader)

    for p in range(N_LABELS * PPL):
        positive = data.labels[:, proto_labels[p]].bool()
        if not positive.any():
            assert not projected[p] and candidates.indices[p] == -1
            assert torch.equal(model.bank.prototypes[p], before[p])
            continue
        act = match.activations[:, p].masked_fill(~positive, float("-inf"))
        best = int(act.argmax())
        assert projected[p] and candidates.indices[p] == best
        torch.testing.assert_close(candidates.activations[p], act[best])
        # the matched patches' tokens, subprototypes renumbered along their chain
        assert sorted(candidates.patches[p].tolist()) == sorted(match.patches[best, p].tolist())
        torch.testing.assert_close(model.bank.prototypes[p], tokens[best, candidates.patches[p]])
        rows, cols = candidates.patches[p] // 4, candidates.patches[p] % 4
        assert (torch.maximum(rows.diff().abs(), cols.diff().abs()) <= 1).all()

    # each projected prototype now matches its own patches exactly on its source image, subprototype by subprototype
    assert model.bank.tie_tolerance == TIE_TOLERANCE
    after = model.bank(tokens, (4, 4))
    rows, protos = candidates.indices[projected], projected.nonzero().squeeze(1)
    torch.testing.assert_close(after.activations[rows, protos], torch.ones(int(projected.sum())))
    assert torch.equal(after.patches[rows, protos], candidates.patches[projected])


@torch.no_grad()
def test_projection_shards_merge_to_single_pass():
    model = make_model()
    data = ToyImages(10, seed=3)
    bank = model.bank
    tokens = model.tokens(data.images)
    indices = torch.arange(10)

    def search(rows):
        cand = empty_candidates(bank.n_prototypes, bank.n_subprototypes, bank.dim, torch.device("cpu"))
        for chunk in rows.split(3):
            match = bank(tokens[chunk], (4, 4))
            cand = update_candidates(
                cand, tokens[chunk], match, data.labels[chunk], indices[chunk], model.prototype_labels
            )
        return cand

    single = search(indices)
    merged = merge_candidates([search(indices[0::2]), search(indices[1::2])])
    for a, b in zip(single, merged):
        torch.testing.assert_close(a, b)


def test_chain_order():
    # width 5. a chain given scrambled: (0,0) (0,1) (1,2) (2,2) as subprototypes 2, 0, 3, 1
    patches = torch.tensor([[1, 12, 0, 7], [0, 1, 2, 3], [6, 6, 6, 6]])
    order = chain_order(patches, width=5, radius=1)
    assert order[1].tolist() == [0, 1, 2, 3]  # already a chain: kept
    assert order[2].tolist() == [0, 1, 2, 3]  # unprojected (all the same patch): kept
    chained = patches[0, order[0]]
    assert sorted(order[0].tolist()) == [0, 1, 2, 3]
    rows, cols = chained // 5, chained % 5
    assert (torch.maximum(rows.diff().abs(), cols.diff().abs()) <= 1).all()
    with pytest.raises(ValueError, match="no greedy match"):
        chain_order(torch.tensor([[0, 2, 4, 20]]), width=5, radius=1)  # no two of them adjacent
    assert chain_order(torch.tensor([[0, 2, 4, 20]]), width=5, radius=4).tolist() == [[0, 1, 2, 3]]


@torch.no_grad()
def test_projection_renumbering_keeps_activations_on_other_images():
    # the activation is a mean over subprototypes, so renumbering alone changes no image's activation
    model = make_model()
    data = ToyImages(9)
    loader = torch.utils.data.DataLoader(WithIndex(data), batch_size=4)
    project_prototypes(model, loader, tie_tolerance=None)
    tokens = model.tokens(data.images)
    before = model.bank(tokens, (4, 4)).activations
    perm = torch.stack([torch.randperm(K) for _ in range(model.bank.n_prototypes)])
    model.bank.prototypes.copy_(model.bank.prototypes.gather(1, perm[..., None].expand_as(model.bank.prototypes)))
    torch.testing.assert_close(model.bank(tokens, (4, 4)).activations, before)
