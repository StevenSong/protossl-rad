"""Pick a pretrained model's released checkpoint on downstream validation AUROC, as RAD-DINO did, by a rule fixed in
advance, the same for every arm. Each candidate checkpoint (in training order, the last = the final one) comes with
its frozen-transfer val probes (protossl_rad.tools.probe_embeddings --part val: slurm/ila.sh --probe-val's stage
linear-probe-val), one per criterion label set, each on the full training split:

1. criterion labels: per label set, the labels with >= --min-val-positives val positives
2. score: the plain mean over the label sets of each one's macro val AUROC over its criterion labels
3. smoothing: the mean over a centered window of --window checkpoints, cut at the ends (the final's = the last two)
4. decision: the final by default; the smoothed argmax (ties to the later checkpoint) only if the paired
   patient-bootstrap 95% lower bound of (argmax - final), smoothed, is > 0. --n-boot draws, each label set's val
   resampled by patient, every draw shared by all candidates; the argmax is the point estimate's, not re-picked per
   draw (the final is a candidate, so that would be degenerate)

    python -m protossl_rad.tools.select_checkpoint --output-path <empty dir> \\
        --candidate <name> <export> <val probe run dir>... (repeated, in training order)

Each probe run dir holds report.json and probs.pt; a candidate's probes must descend from its export (its sha256 is in
the probe's embeddings provenance), and every candidate's probes of a label set must share the val images, patients and
labels. Writes selection.json (the rule, every candidate's scores, the bootstrap, the choice and the sha256 of every
input) and protossl_export.pth, a copy of the chosen export: the stage the reported runs read.
"""

import argparse
import json
import math
import os
import shutil

import torch

from protossl_rad.datasets import file_sha256
from protossl_rad.probing import _interval, _patient_index, auroc, patient_resample

SELECTION_FILE = "selection.json"
EXPORT_FILE = "protossl_export.pth"
PROBE_FILES = ("report.json", "probs.pt")
PART = "val"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--candidate",
        nargs="+",
        action="append",
        required=True,
        metavar="NAME EXPORT PROBE_DIR",
        help="a candidate: its name, full path to its export, full paths to its val probe run dirs (one per "
        "criterion label set); repeated, in training order, the final checkpoint last",
    )
    parser.add_argument("--output-path", required=True, help="directory, must not exist or be empty")
    parser.add_argument("--min-val-positives", type=int, default=20, help="a criterion label's val positives")
    parser.add_argument("--window", type=int, default=3, help="checkpoints in the smoothing window, odd")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--random-seed", type=int, default=0, help="the bootstrap's")
    args = parser.parse_args(argv)
    for c in args.candidate:
        if len(c) < 3:
            parser.error(f"--candidate {' '.join(c)}: expected NAME EXPORT PROBE_DIR...")
    names = [c[0] for c in args.candidate]
    if len(set(names)) != len(names):
        parser.error(f"candidate names repeat: {names}")
    if args.n_boot < 1:
        parser.error("--n-boot: the decision needs at least one draw")
    if args.window < 1 or args.window % 2 == 0:
        parser.error(f"--window {args.window}: expected an odd count")
    return args


def input_files(options: dict) -> dict[str, str]:
    """
    a stage's inputs from its parsed options (protossl_rad.tools.stage_runs): input name -> full path, every
    candidate's export and its probes' files
    """
    files = {}
    for name, export, *probes in options["candidate"]:
        files[f"{name}/export"] = export
        for i, probe in enumerate(probes):
            for f in PROBE_FILES:
                files[f"{name}/probe{i}/{f}"] = os.path.join(probe, f)
    return files


def weights_sha256s(meta: dict) -> set[str]:
    # every pretrained_weights_sha256 in a stage's nested provenance: the exports its chain started from
    out = set()
    for key, value in meta.items():
        if key == "pretrained_weights_sha256":
            out.add(value)
        elif isinstance(value, dict):
            out |= weights_sha256s(value)
    return out


def read_probe(path: str) -> dict:
    """
    a linear-probe run dir: its label set and data, the val part's logits / labels / patients / image keys, and the
    report's val AUROC per label (a cross-check of the logits)
    """
    files = {f: os.path.realpath(os.path.join(path, f)) for f in PROBE_FILES}
    with open(files["report.json"]) as f:
        report = json.load(f)
    probs = torch.load(files["probs.pt"], map_location="cpu", weights_only=True)
    meta = report["embeddings_meta"]
    if report.get("part") != PART or PART not in probs:
        raise ValueError(f"{path} isn't a {PART} probe (probe_embeddings --part {PART}, stage linear-probe-val)")
    if meta.get("train_subset") is not None or meta.get("label_subset") is not None:
        raise ValueError(f"{path} was fit on a training or label subset, not the full training split")
    return {
        "path": path,
        "realpath": os.path.realpath(path),
        "sha256": {f: file_sha256(p) for f, p in files.items()},
        "label_set": meta["label_set"],
        "label_set_id": meta["label_set_id"],
        "data_manifest": meta["data_manifest"],
        "data_manifest_sha256": meta["data_manifest_sha256"],
        "label_names": report["label_names"],
        "C": report["C"],
        "weights_sha256s": weights_sha256s(meta),
        "logits": probs[PART]["logits"].double(),
        "labels": probs[PART]["labels"],
        "source_ids": probs[PART]["source_ids"],
        "image_keys": list(probs[PART]["image_keys"]),
        "report_auroc": report["parts"][PART]["auroc"],
    }


def smooth(scores: torch.Tensor, window: int) -> torch.Tensor:
    """(K, ...) scores in training order -> the mean over a centered window of checkpoints, cut at the ends"""
    half = window // 2
    k = scores.shape[0]
    return torch.stack([scores[max(0, i - half) : i + half + 1].mean(0) for i in range(k)])


def last_argmax(x: torch.Tensor) -> int:
    # the argmax, ties to the later index
    return len(x) - 1 - int(torch.argmax(x.flip(0)))


def label_auroc(probe: dict, columns: list[int], index: torch.Tensor | None = None) -> torch.Tensor:
    # a probe's val AUROC of these labels, on the val images at index (None: all)
    logits, labels = probe["logits"][:, columns], probe["labels"][:, columns]
    return auroc(logits, labels) if index is None else auroc(logits[index], labels[index])


def select(candidates: list[dict], min_val_positives: int, window: int, n_boot: int, seed: int) -> dict:
    """
    :param candidates: in training order, each {"name", "probes": label set -> read_probe}
    :returns: the selection's report: criterion labels, every candidate's scores, the bootstrap and the choice
    """
    label_sets = sorted(candidates[0]["probes"])
    final = candidates[-1]
    criterion, data = {}, {}
    for ls in label_sets:
        ref = final["probes"][ls]
        for c in candidates:
            p = c["probes"][ls]
            same = (
                p["label_names"] == ref["label_names"]
                and p["image_keys"] == ref["image_keys"]
                and torch.equal(p["labels"], ref["labels"])
                and torch.equal(p["source_ids"], ref["source_ids"])
                and p["data_manifest_sha256"] == ref["data_manifest_sha256"]
                and p["label_set_id"] == ref["label_set_id"]
                and p["C"] == ref["C"]
            )
            if not same:
                raise ValueError(f"{c['name']}'s {ls} probe doesn't share the final's val data, labels or probe C")
        positives = (ref["labels"] == 1).sum(0)
        criterion[ls] = [i for i, n in enumerate(positives.tolist()) if n >= min_val_positives]
        if not criterion[ls]:
            raise ValueError(f"{ls} has no label with >= {min_val_positives} val positives")
        data[ls] = {
            "data_manifest": ref["data_manifest"],
            "data_manifest_sha256": ref["data_manifest_sha256"],
            "label_set_id": ref["label_set_id"],
            "C": ref["C"],
            "val_images": len(ref["image_keys"]),
            "val_patients": int(ref["source_ids"].unique().numel()),
            "val_positives": dict(zip(ref["label_names"], positives.tolist())),
            "criterion_labels": [ref["label_names"][i] for i in criterion[ls]],
        }

    def scores(index: dict[str, torch.Tensor]) -> torch.Tensor:
        # (K,) the score of every candidate on the val images at index
        return torch.tensor(
            [
                torch.stack([label_auroc(c["probes"][ls], criterion[ls], index[ls]).nanmean() for ls in label_sets])
                .mean()
                .item()
                for c in candidates
            ],
            dtype=torch.float64,
        )

    # candidate -> label set -> (criterion labels,) val AUROC
    point = [{ls: label_auroc(c["probes"][ls], criterion[ls]) for ls in label_sets} for c in candidates]
    per_set = torch.tensor(
        [[point[k][ls].nanmean().item() for ls in label_sets] for k in range(len(candidates))], dtype=torch.float64
    )
    score = per_set.mean(1)
    smoothed = smooth(score, window)
    best = last_argmax(smoothed)

    layouts = {ls: _patient_index(final["probes"][ls]["source_ids"]) for ls in label_sets}
    gen = torch.Generator().manual_seed(seed)
    boot = torch.empty(n_boot, len(candidates), dtype=torch.float64)
    for b in range(n_boot):
        index = {}
        for ls in label_sets:  # sorted: the draws don't depend on the order the candidates list their probes in
            order, starts, counts = layouts[ls]
            pick = torch.randint(len(starts), (len(starts),), generator=gen)
            index[ls] = patient_resample(order, starts, counts, pick)
        boot[b] = smooth(scores(index), window)
    diff = boot - boot[:, -1:]  # every candidate's smoothed score minus the final's, per draw
    diff_ci = _interval(diff[:, best])
    chosen = best if best != len(candidates) - 1 and diff_ci[0] > 0 else len(candidates) - 1
    return {
        "label_sets": data,
        "candidates": [
            {
                "name": c["name"],
                "score": float(score[k]),
                "smoothed": float(smoothed[k]),
                "macro_val_auroc": {ls: float(per_set[k, j]) for j, ls in enumerate(label_sets)},
                "val_auroc": {
                    ls: dict(zip(data[ls]["criterion_labels"], point[k][ls].tolist())) for ls in label_sets
                },
                "smoothed_minus_final_ci": None if k == len(candidates) - 1 else _interval(diff[:, k]),
            }
            for k, c in enumerate(candidates)
        ],
        "final": final["name"],
        "argmax": candidates[best]["name"],
        "argmax_minus_final": float(smoothed[best] - smoothed[-1]),
        "argmax_minus_final_ci": diff_ci,
        "chosen": candidates[chosen]["name"],
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if os.path.isdir(args.output_path) and os.listdir(args.output_path):
        raise FileExistsError(f"{args.output_path} is not empty")
    candidates, inputs = [], []
    for name, export, *probe_dirs in args.candidate:
        # exports and probes may be read through a stage's latest/: record and copy the files they point to now
        export_file = os.path.realpath(export)
        export_sha256 = file_sha256(export_file)
        probes = {}
        for d in probe_dirs:
            p = read_probe(d)
            if p["label_set"] in probes:
                raise ValueError(f"candidate {name} has two {p['label_set']} probes")
            if export_sha256 not in p["weights_sha256s"]:
                raise ValueError(f"candidate {name}'s probe {d} doesn't descend from its export {export}")
            for i, label in enumerate(p["label_names"]):
                report, mine = p["report_auroc"][label], float(label_auroc(p, [i])[0])
                if not (math.isnan(report) and math.isnan(mine) or abs(report - mine) < 1e-9):
                    raise ValueError(f"{d}: val AUROC of {label} from probs.pt doesn't match report.json")
            probes[p["label_set"]] = p
        if candidates and sorted(probes) != sorted(candidates[0]["probes"]):
            raise ValueError(f"candidate {name}'s label sets {sorted(probes)} differ from the first candidate's")
        candidates.append({"name": name, "probes": probes})
        inputs.append(
            {
                "name": name,
                "export": export,
                "export_realpath": export_file,
                "export_sha256": export_sha256,
                "probes": {
                    ls: {
                        "path": p["path"],
                        "realpath": p["realpath"],
                        **{f"{f}_sha256": sha for f, sha in p["sha256"].items()},
                    }
                    for ls, p in sorted(probes.items())
                },
            }
        )
    result = select(candidates, args.min_val_positives, args.window, args.n_boot, args.random_seed)
    chosen = next(c for c in inputs if c["name"] == result["chosen"])
    selection = {
        "rule": {
            "min_val_positives": args.min_val_positives,
            "window": args.window,
            "n_boot": args.n_boot,
            "random_seed": args.random_seed,
            "score": "mean over label sets of the macro val AUROC over each one's criterion labels",
            "decision": "the final, unless the paired patient-bootstrap 95% lower bound of the smoothed argmax minus "
            "the final is > 0; ties to the later checkpoint",
        },
        **result,
        "chosen_export": chosen["export_realpath"],
        "chosen_export_sha256": chosen["export_sha256"],
        "inputs": inputs,
        "commit": os.environ.get("PROTOSSL_RAD_COMMIT"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    os.makedirs(args.output_path, exist_ok=True)
    out = {f: os.path.join(args.output_path, f) for f in (EXPORT_FILE, SELECTION_FILE)}
    shutil.copyfile(chosen["export_realpath"], f"{out[EXPORT_FILE]}.tmp")
    if file_sha256(f"{out[EXPORT_FILE]}.tmp") != chosen["export_sha256"]:
        raise ValueError(f"the copy of {chosen['export_realpath']} doesn't match its sha256")
    os.replace(f"{out[EXPORT_FILE]}.tmp", out[EXPORT_FILE])
    with open(f"{out[SELECTION_FILE]}.tmp", "w") as f:
        json.dump(selection, f, indent=2)
    os.replace(f"{out[SELECTION_FILE]}.tmp", out[SELECTION_FILE])
    print(json.dumps({k: v for k, v in selection.items() if k != "inputs"}, indent=2))
    lo, hi = result["argmax_minus_final_ci"]
    print(
        f"argmax {result['argmax']} - final {result['final']}: {result['argmax_minus_final']:+.4f} "
        f"[{lo:+.4f}, {hi:+.4f}] -> chosen {result['chosen']}"
    )


if __name__ == "__main__":
    main()
