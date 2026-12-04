import itertools
import json
import os

import numpy as np
import pytest
import torch

from protossl_rad.defines import UNKNOWN_LABEL
from protossl_rad.downstream import (
    assign_prototypes,
    assigned_supproto,
    association_matrix,
    bank_activations,
    probe,
    run_frozen,
    solve_assignment,
    trimmed_mean_and_robust_std,
)
from protossl_rad.models import VisionTransformer
from protossl_rad.probing import average_precision
from protossl_rad.prototypes import PrototypeBank
from protossl_rad.supproto._push import TIE_TOLERANCE

VIT = {"img_size": 56, "patch_size": 14, "embed_dim": 32, "depth": 2, "num_heads": 4, "layerscale": 1e-5}
N_LABELS, K = 3, 4

# ---------------------------------------------------------------------------------------------------------------------
# references: ProtoSSL protossl/models/helpers/_prototype_ilp_assigner.py, numpy, as written there
# ---------------------------------------------------------------------------------------------------------------------


def ref_winsorize(x, lower=0.01, upper=0.99):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    lo = np.quantile(x, lower)
    hi = np.quantile(x, upper)
    return np.clip(x, lo, hi)


def ref_trimmed_mean(x, trim=0.10):
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n == 0:
        return 0.0
    k = int(trim * n)
    x_sorted = np.sort(x)
    if 2 * k >= n:
        return float(np.mean(x_sorted))
    return float(np.mean(x_sorted[k : n - k]))


def ref_robust_std(x, lower=0.01, upper=0.99):
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2:
        return 0.0
    x_w = ref_winsorize(x, lower=lower, upper=upper)
    return float(np.std(x_w, ddof=1))


def ref_association_all_negatives(A, Y, trim=0.10, eps=1e-6, n_min=1):
    # build_association_matrix when every repeat uses all negatives (no more negatives than positives)
    _, P = A.shape
    C = Y.shape[1]
    M = np.full((P, C), np.nan)
    for c in range(C):
        pos_idx = np.where(Y[:, c] == 1)[0]
        neg_idx = np.where(Y[:, c] == 0)[0]
        if pos_idx.size < n_min or neg_idx.size == 0:
            continue
        assert neg_idx.size <= pos_idx.size
        for k in range(P):
            pos_vals, neg_vals = A[pos_idx, k], A[neg_idx, k]
            mu_pos, s_pos = ref_trimmed_mean(pos_vals, trim), ref_robust_std(pos_vals)
            mu_neg, s_neg = ref_trimmed_mean(neg_vals, trim), ref_robust_std(neg_vals)
            sigma = np.sqrt((s_pos**2 + s_neg**2) / 2.0)
            M[k, c] = (mu_pos - mu_neg) / (sigma + eps)
    return M


# ---------------------------------------------------------------------------------------------------------------------
# assignment
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 9, 10, 11, 57, 400])
def test_trimmed_mean_and_robust_std_match_protossl(n):
    x = torch.randn(5, n, generator=torch.Generator().manual_seed(n), dtype=torch.float64) ** 3
    mean, std = trimmed_mean_and_robust_std(x)
    for i in range(5):
        assert mean[i].item() == pytest.approx(ref_trimmed_mean(x[i].numpy()), rel=1e-12, abs=1e-12)
        assert std[i].item() == pytest.approx(ref_robust_std(x[i].numpy()), rel=1e-12, abs=1e-12)


def test_association_matches_protossl_without_resampling():
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(60, 7, generator=gen)
    # positives outnumber negatives for every label, so every repeat sees all negatives
    y = (torch.rand(60, 3, generator=gen) < 0.7).long()
    y[0], y[1] = 0, 1
    ref = ref_association_all_negatives(a.numpy(), y.numpy())
    got, valid = association_matrix(a, y, chunk_size=3)
    assert valid.all()
    np.testing.assert_allclose(got.numpy(), ref, rtol=1e-10, atol=1e-10)


def test_association_leaves_out_unknown_labels():
    gen = torch.Generator().manual_seed(1)
    a = torch.randn(40, 5, generator=gen)
    y = (torch.rand(40, 2, generator=gen) < 0.7).long()
    y[0], y[1] = 0, 1
    unknown = torch.zeros_like(y, dtype=torch.bool)
    unknown[30:, 0] = True
    masked = y.masked_fill(unknown, UNKNOWN_LABEL)
    got, _ = association_matrix(a, masked)
    # label 0 as if its unknown rows weren't there, label 1 untouched
    np.testing.assert_allclose(got[:, 0].numpy(), association_matrix(a[:30], y[:30, :1])[0][:, 0].numpy(), rtol=1e-12)
    np.testing.assert_allclose(got[:, 1].numpy(), association_matrix(a, y[:, 1:])[0][:, 0].numpy(), rtol=1e-12)


def test_association_with_resampled_negatives():
    gen = torch.Generator().manual_seed(2)
    n = 300
    y = (torch.rand(n, 2, generator=gen) < 0.1).long()  # few positives, so negatives are resampled
    a = torch.randn(n, 6, generator=gen)
    a[:, 0] += 3 * y[:, 0]  # prototype 0 fires on label 0, prototype 1 on label 1
    a[:, 1] += 3 * y[:, 1]
    m1, valid = association_matrix(a, y, seed=0, chunk_size=4)
    m2, _ = association_matrix(a, y, seed=0, chunk_size=4)
    m3, _ = association_matrix(a, y, seed=1, chunk_size=4)
    assert valid.all()
    torch.testing.assert_close(m1, m2)  # seeded
    assert not torch.equal(m1, m3)  # the negatives really are resampled
    assert m1[:, 0].argmax() == 0 and m1[:, 1].argmax() == 1
    assert m1[0, 0] > 2 and m1[1, 1] > 2


def test_association_invalid_labels():
    a = torch.randn(10, 4)
    y = torch.zeros(10, 2, dtype=torch.long)
    y[:, 1] = 1  # label 0: no positives, label 1: no negatives
    m, valid = association_matrix(a, y)
    assert not valid.any() and m.isnan().all()
    with pytest.raises(ValueError, match="no effect sizes"):
        solve_assignment(m, 1)


def brute_force_assignment(m, k):
    # best total over every way of giving k distinct prototypes to each label
    p, c = m.shape
    best, best_sets = -np.inf, None
    for perm in itertools.permutations(range(p), c * k):
        sets = [sorted(perm[i * k : (i + 1) * k]) for i in range(c)]
        total = sum(m[q, i] for i, s in enumerate(sets) for q in s)
        if total > best + 1e-12:
            best, best_sets = total, sets
    return best, best_sets


@pytest.mark.parametrize("seed", range(5))
def test_solve_assignment_is_optimal(seed):
    m = torch.randn(6, 2, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    indices = solve_assignment(m, 2)
    assert indices.shape == (2, 2)
    assert len(set(indices.flatten().tolist())) == 4
    assert (indices.diff(dim=1) > 0).all()  # ascending per label
    best, sets = brute_force_assignment(m.numpy(), 2)
    got = sum(m[q, i].item() for i in range(2) for q in indices[i].tolist())
    assert got == pytest.approx(best)
    assert indices.tolist() == sets


def test_solve_assignment_needs_enough_prototypes():
    with pytest.raises(ValueError, match="can't fill"):
        solve_assignment(torch.randn(5, 3), 2)


def test_assign_prototypes_counts():
    gen = torch.Generator().manual_seed(3)
    a = torch.randn(50, 12, generator=gen)
    y = (torch.rand(50, 3, generator=gen) < 0.4).long()
    y[0, 2] = UNKNOWN_LABEL
    out = assign_prototypes(a, y, 2)
    assert out.indices.shape == (3, 2)
    assert out.n_positive.tolist() == (y == 1).sum(0).tolist()
    assert out.n_negative.tolist() == (y == 0).sum(0).tolist()
    assert out.association.shape == (12, 3)


# ---------------------------------------------------------------------------------------------------------------------
# average precision
# ---------------------------------------------------------------------------------------------------------------------


def test_average_precision_known_values():
    # sklearn's docstring example: AP 0.8333
    scores = torch.tensor([[0.1], [0.4], [0.35], [0.8]])
    labels = torch.tensor([[0], [0], [1], [1]])
    assert average_precision(scores, labels).item() == pytest.approx(5 / 6)
    # tied scores enter together: one threshold at precision 1/2
    assert average_precision(torch.tensor([[0.5], [0.5]]), torch.tensor([[1], [0]])).item() == pytest.approx(0.5)
    # 1, 0, 1 in score order: recall 1/2 at precision 1, then 1/2 at precision 2/3
    s = torch.tensor([[3.0], [2.0], [1.0]])
    assert average_precision(s, torch.tensor([[1], [0], [1]])).item() == pytest.approx(0.5 + 1 / 3)


def test_average_precision_unknown_and_empty():
    scores = torch.tensor([[0.9, 0.1], [0.8, 0.2], [0.1, 0.3]])
    labels = torch.tensor([[1, 0], [UNKNOWN_LABEL, 0], [0, 0]])
    ap = average_precision(scores, labels)
    assert ap[0].item() == pytest.approx(1.0)  # the unknown row is left out
    assert ap[1].isnan()  # no positives


# ---------------------------------------------------------------------------------------------------------------------
# model, probe, end to end
# ---------------------------------------------------------------------------------------------------------------------


def make_backbone_and_bank(n_prototypes=12, seed=0):
    torch.manual_seed(seed)
    vit = VisionTransformer(**VIT)
    with torch.no_grad():
        for t in [*vit.parameters(), *vit.buffers()]:
            t.add_(0.1 * torch.randn_like(t))
    bank = PrototypeBank(n_prototypes=n_prototypes, n_subprototypes=K, dim=VIT["embed_dim"])
    return vit.eval(), bank


class Toy(torch.utils.data.Dataset):
    # 2 images per patient; every label has positives and negatives; one unknown label
    def __init__(self, n, seed=0):
        gen = torch.Generator().manual_seed(seed)
        self.images = torch.randn(n, 3, 56, 56, generator=gen)
        self.labels = (torch.rand(n, N_LABELS, generator=gen) < 0.5).long()
        self.labels[0], self.labels[1] = 1, 0
        self.labels[2, 0] = UNKNOWN_LABEL

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return {"image": self.images[i], "label": self.labels[i], "source_id": torch.tensor(i // 2)}


def test_assigned_supproto_takes_the_assigned_prototypes():
    vit, bank = make_backbone_and_bank()
    indices = torch.tensor([[5, 7], [0, 11], [2, 3]])
    model = assigned_supproto(vit, bank, indices)
    assert model.backbone is vit
    assert model.n_labels == 3 and model.n_prototypes_per_label == 2
    torch.testing.assert_close(model.bank.prototypes, bank.prototypes[indices.flatten()])
    assert model.prototype_labels.tolist() == [0, 0, 1, 1, 2, 2]


def test_bank_activations_match_the_supproto_forward():
    vit, bank = make_backbone_and_bank()
    data = Toy(6)
    loader = torch.utils.data.DataLoader(data, batch_size=4)
    out = bank_activations(vit, bank, loader, torch.device("cpu"), autocast_dtype=None)
    assert out["activations"].shape == (6, 12)
    model = assigned_supproto(vit, bank, torch.arange(12).view(3, 4))
    with torch.no_grad():
        _, match = model(data.images)
    torch.testing.assert_close(out["activations"], match.activations)
    torch.testing.assert_close(out["labels"], data.labels)
    assert out["source_ids"].tolist() == [0, 0, 1, 1, 2, 2]


def test_probe_single_l2_and_bootstrap():
    gen = torch.Generator().manual_seed(4)
    y = {p: (torch.rand(n, 2, generator=gen) < 0.5).long() for p, n in [("train", 80), ("val", 20), ("test", 40)]}
    x = {p: v.float() * 2 + 0.5 * torch.randn(v.shape, generator=gen) for p, v in y.items()}  # separable-ish
    ids = {p: torch.arange(len(v)) // 2 for p, v in y.items()}
    report, probs = probe(x, y, ids, ["a", "b"], l2_grid=[1e-3], n_boot=50)
    assert report["l2"] == 1e-3 and report["val_macro_auroc_by_l2"] == {}
    assert set(report["parts"]) == {"test"} and probs["test"].shape == (40, 2)
    r = report["parts"]["test"]
    assert r["macro_auroc"] > 0.9
    assert r["macro_auroc_ci"][0] <= r["macro_auroc"] <= r["macro_auroc_ci"][1] + 1e-9
    assert set(r["auprc_ci"]) == {"a", "b"}
    report, _ = probe(x, y, ids, ["a", "b"], n_boot=0)
    assert len(report["val_macro_auroc_by_l2"]) > 1 and "macro_auroc_ci" not in report["parts"]["test"]


def test_run_frozen_end_to_end(tmp_path):
    vit, bank = make_backbone_and_bank(n_prototypes=12)
    source = bank.prototypes.detach().clone()
    datasets = {"train": Toy(16, seed=0), "val": Toy(8, seed=1), "test": Toy(10, seed=2)}
    report = run_frozen(
        backbone=vit,
        bank=bank,
        datasets=datasets,
        label_names=["a", "b", "c"],
        n_per_label=2,
        output_dir=str(tmp_path),
        device=torch.device("cpu"),
        batch_size=4,
        num_workers=0,
        n_boot=20,
        meta={"objective": "toy"},
    )
    for f in ["assigned_bank.pt", "features.pt", "probs.pt", "report.json"]:
        assert os.path.exists(tmp_path / f)
    with open(tmp_path / "report.json") as f:
        assert json.load(f) == json.loads(json.dumps(report))
    torch.testing.assert_close(bank.prototypes, source)  # the source bank is untouched

    saved = torch.load(tmp_path / "assigned_bank.pt", weights_only=True)
    indices = saved["source_indices"]
    assert indices.shape == (3, 2) and len(indices.flatten().unique()) == 6
    torch.testing.assert_close(saved["prototypes_assigned"], source[indices.flatten()])
    assert report["push"]["pushed"] == 6

    # each pushed prototype is its source image's tokens at the matched patches, from an image positive for the
    # prototype's label (the unknown label of image 2 doesn't count), and with the push's tie tolerance it matches
    # those patches again there
    assert saved["tie_tolerance"] == TIE_TOLERANCE and report["push"]["tie_tolerance"] == TIE_TOLERANCE
    assert report["push"]["source_reproduced"] == 1.0
    assert report["push"]["source_activation_min"] == pytest.approx(1.0, abs=1e-5)
    push = saved["push"]
    train = datasets["train"]
    model = assigned_supproto(vit, bank, indices)
    for p in range(6):
        image = int(push["indices"][p])
        assert train.labels[image, p // 2] == 1
        with torch.no_grad():
            tokens = model.tokens(train.images[image : image + 1])[0]
        torch.testing.assert_close(saved["prototypes_pushed"][p], tokens[push["patches"][p]])
    features = torch.load(tmp_path / "features.pt", weights_only=True)
    assert features["train"]["activations"].shape == (16, 6) and features["test"]["activations"].shape == (10, 6)
    assert report["splits"]["train"]["patients"] == 8
    assert report["meta"] == {"objective": "toy"}
    assert set(report["probe"]["parts"]) == {"test"}
    assert torch.load(tmp_path / "probs.pt", weights_only=True)["test"].shape == (10, 3)


def test_assigned_supproto_matches_as_its_source():
    vit, bank = make_backbone_and_bank()
    bank.tie_tolerance = 1e-4
    assert assigned_supproto(vit, bank, torch.arange(12).view(3, 4)).bank.tie_tolerance == 1e-4
