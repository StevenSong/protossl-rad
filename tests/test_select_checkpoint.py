import json

import pytest
import torch

from protossl_rad.datasets import file_sha256
from protossl_rad.probing import auroc
from protossl_rad.tools import select_checkpoint as sc
from protossl_rad.tools import stage_runs, verify_runs

N, LABELS = 300, ["a", "b", "rare"]


def val_labels(seed: int) -> torch.Tensor:
    # 2 images per patient; "rare" has < 20 positives, so it's no criterion label
    gen = torch.Generator().manual_seed(seed)
    y = (torch.rand(N, 3, generator=gen) < 0.3).long()
    y[:, 2] = 0
    y[:10, 2] = 1
    return y


def write_candidate(root, name: str, strengths: dict, label_sets=("x-overlap", "y-overlap"), noise_seed=0, **meta):
    # an export (any bytes) and one probe run dir per label set: val logits = strength * signal + noise, by default the
    # same noise for every candidate so only the strength differs; report.json's val AUROC computed from them as the
    # probe's
    export = root / name / "protossl_export.pth"
    export.parent.mkdir(parents=True)
    export.write_bytes(f"export {name}".encode())
    probes = []
    for i, ls in enumerate(label_sets):
        y = val_labels(i)
        noise = torch.randn(N, 3, generator=torch.Generator().manual_seed(100 * noise_seed + i))
        logits = (strengths[ls] * (2 * y - 1) + noise).float()
        d = root / name / ls
        d.mkdir()
        per_label = auroc(logits, y)
        report = {
            "part": "val",
            "label_names": LABELS,
            "C": 5e-4,
            "embeddings_meta": {
                "label_set": ls,
                "label_set_id": f"id-{ls}",
                "data_manifest": f"/m/{ls}",
                "data_manifest_sha256": f"sha-{ls}",
                "train_subset": None,
                "label_subset": None,
                "source_meta": {"pretrained_weights_sha256": file_sha256(export)},
                **meta,
            },
            "parts": {"val": {"auroc": dict(zip(LABELS, per_label.tolist()))}},
        }
        (d / "report.json").write_text(json.dumps(report))
        val = {
            "probs": torch.sigmoid(logits),
            "logits": logits,
            "labels": y,
            "image_keys": [f"{ls}/{j}" for j in range(N)],
            "source_ids": torch.arange(N) // 2,
        }
        torch.save({"val": val}, d / "probs.pt")
        probes.append(str(d))
    return [name, str(export), *probes]


def run(tmp_path, candidates, *extra):
    out = tmp_path / "out"
    flat = [a for c in candidates for a in ["--candidate", *c]]
    sc.main(["--output-path", str(out), "--n-boot", "200", *extra, *flat])
    return json.loads((out / sc.SELECTION_FILE).read_text()), out


def test_smooth_and_ties():
    s = torch.tensor([1.0, 2.0, 6.0, 1.0])
    assert sc.smooth(s, 3).tolist() == [1.5, 3.0, 3.0, 3.5]  # the ends average 2, the final's = the last two
    assert sc.smooth(s, 1).tolist() == s.tolist()
    assert sc.last_argmax(torch.tensor([1.0, 3.0, 3.0, 2.0])) == 2


def test_final_by_default(tmp_path):
    # equally good candidates whose val scores differ by noise only: an earlier argmax, within the noise
    strengths = {"x-overlap": 1.0, "y-overlap": 1.0}
    cands = [write_candidate(tmp_path, f"c{k}", strengths, noise_seed=k + 1) for k in range(5)]
    s, out = run(tmp_path, cands)
    assert s["argmax"] != "c4" and s["argmax_minus_final"] > 0
    assert s["argmax_minus_final_ci"][0] <= 0 and s["chosen"] == "c4"
    assert s["label_sets"]["x-overlap"]["criterion_labels"] == ["a", "b"]  # rare: 10 val positives
    assert set(s["candidates"][0]["val_auroc"]["x-overlap"]) == {"a", "b"}
    assert s["candidates"][-1]["smoothed_minus_final_ci"] is None
    assert file_sha256(out / sc.EXPORT_FILE) == s["chosen_export_sha256"] == file_sha256(cands[-1][1])


def test_argmax_when_clearly_better(tmp_path):
    strengths = [0.2, 1.5, 1.5, 1.5, 0.2]
    cands = [write_candidate(tmp_path, f"c{k}", {"x-overlap": v, "y-overlap": 0.3}) for k, v in enumerate(strengths)]
    s, out = run(tmp_path, cands)
    assert s["argmax"] == "c2" and s["argmax_minus_final_ci"][0] > 0 and s["chosen"] == "c2"
    # the score: the mean over label sets of the macro over criterion labels, smoothed over 3
    c = s["candidates"]
    for k in range(5):
        assert c[k]["score"] == pytest.approx(sum(c[k]["macro_val_auroc"].values()) / 2)
    assert c[4]["smoothed"] == pytest.approx((c[3]["score"] + c[4]["score"]) / 2)
    assert open(out / sc.EXPORT_FILE, "rb").read() == b"export c2"
    # the same draws whatever order a candidate lists its probes in
    swapped, _ = run(tmp_path / "swapped", [[n, e, p2, p1] for n, e, p1, p2 in cands])
    assert swapped["argmax_minus_final_ci"] == s["argmax_minus_final_ci"]


def test_checks(tmp_path):
    a = write_candidate(tmp_path, "a", {"x-overlap": 1, "y-overlap": 1})
    b = write_candidate(tmp_path, "b", {"x-overlap": 1, "y-overlap": 1})
    with pytest.raises(ValueError, match="doesn't descend from its export"):
        run(tmp_path, [a, [b[0], a[1], *b[2:]]])
    c = write_candidate(tmp_path, "c", {"x-overlap": 1}, label_sets=("x-overlap",))
    with pytest.raises(ValueError, match="label sets"):
        run(tmp_path, [a, c])
    d = write_candidate(tmp_path, "d", {"x-overlap": 1, "y-overlap": 1}, train_subset=256)
    with pytest.raises(ValueError, match="training or label subset"):
        run(tmp_path, [a, d])
    e = write_candidate(tmp_path, "e", {"x-overlap": 1, "y-overlap": 1})
    probs = torch.load(f"{e[2]}/probs.pt", weights_only=True)
    probs["val"]["labels"][0, 0] = 1 - probs["val"]["labels"][0, 0]
    torch.save(probs, f"{e[2]}/probs.pt")
    with pytest.raises(ValueError, match="doesn't match report.json"):
        run(tmp_path, [a, e])
    f = write_candidate(tmp_path, "f", {"x-overlap": 1, "y-overlap": 1})
    report = json.loads((tmp_path / "f" / "x-overlap" / "report.json").read_text())
    (tmp_path / "f" / "x-overlap" / "report.json").write_text(json.dumps({**report, "part": "test"}))
    with pytest.raises(ValueError, match="isn't a val probe"):
        run(tmp_path, [a, f])
    with pytest.raises(SystemExit):
        sc.parse_args(["--output-path", "o", "--candidate", "a", "e", "p", "--window", "2"])


def test_stage_inputs_and_verify(tmp_path, capsys):
    cands = [write_candidate(tmp_path, f"c{k}", {"x-overlap": 1, "y-overlap": 1}) for k in range(3)]
    module = "protossl_rad.tools.select_checkpoint"
    options = stage_runs.stage_options(module, [a for c in cands for a in ["--candidate", *c]])
    records = stage_runs.input_records(module, options)
    assert len(records) == 3 * (1 + 2 * 2) and records["c1/probe0/probs.pt"]["sha256"] == file_sha256(
        f"{cands[1][2]}/probs.pt"
    )
    s, out = run(tmp_path, cands)
    assert verify_runs.verify([str(out)]) == []
    assert "select-checkpoint (copy of c2)" in capsys.readouterr().out
    (tmp_path / "c0" / "x-overlap" / "probs.pt").write_bytes(b"changed")
    assert any("c0 x-overlap probe" in p for p in verify_runs.verify([str(out)]))
