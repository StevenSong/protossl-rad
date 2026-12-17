"""The linear probe on a compute-embeddings stage's embeddings.pt (as ProtoSSL's scripts/_linear_probe.py +
_eval_probs_bootstrapped.py): one logistic regression per label on the standardized train embeddings with ProtoSSL's
fixed C (sklearn's convention), scored on one part with AUROC / AUPRC per label and macro and 95% patient-bootstrap
intervals (ProtoSSL: a per-label image bootstrap): test by default, val with --part val (checkpoint selection, a run of
its own; nothing is tuned on val here). On the CPU, as ProtoSSL's.

    python -m protossl_rad.tools.probe_embeddings --prototype-embeddings <embeddings.pt> --output-path <empty dir> \
        [--part val]

writes report.json (and prints it) and probs.pt (the scored part -> (N, C) probabilities and logits, its labels,
image_keys and source_ids: what a paired bootstrap over checkpoints needs, see protossl_rad.tools.select_checkpoint).
"""

import argparse
import json
import os

import torch

from protossl_rad.datasets import file_sha256
from protossl_rad.downstream import PROBE_C, probe


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prototype-embeddings", required=True, help="full path to a compute-embeddings embeddings.pt")
    parser.add_argument("--output-path", required=True, help="directory, must not exist or be empty")
    parser.add_argument(
        "--part", choices=("test", "val"), default="test", help="the part scored (val: checkpoint selection)"
    )
    parser.add_argument("--random-seed", type=int, default=0, help="the bootstrap's")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--C", type=float, default=PROBE_C, help="inverse L2 strength, as sklearn's LogisticRegression")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if os.path.isdir(args.output_path) and os.listdir(args.output_path):
        raise FileExistsError(f"{args.output_path} is not empty")
    # --prototype-embeddings may be a stage's latest/, which can move to a new run: read the file it points to now
    # (published files never change), whose sha256 the report records
    embeddings_file = os.path.realpath(args.prototype_embeddings)
    embeddings_sha256 = file_sha256(embeddings_file)
    data = torch.load(embeddings_file, map_location="cpu", weights_only=True)
    parts = ["train", args.part]
    missing = set(parts) - set(data)
    if missing:
        raise ValueError(f"{args.prototype_embeddings} has no {sorted(missing)} part")
    report, logits = probe(
        {p: data[p]["embeddings"] for p in parts},
        {p: data[p]["labels"] for p in parts},
        {p: data[p]["source_ids"] for p in parts},
        data["label_names"],
        part=args.part,
        c=args.C,
        n_boot=args.n_boot,
        seed=args.random_seed,
    )
    report = {
        "prototype_embeddings": os.path.abspath(args.prototype_embeddings),
        "prototype_embeddings_realpath": embeddings_file,
        "prototype_embeddings_sha256": embeddings_sha256,
        "label_names": data["label_names"],
        "part": args.part,
        "n_images": {p: len(data[p]["labels"]) for p in parts},
        "embeddings_meta": data["meta"],
        "commit": os.environ.get("PROTOSSL_RAD_COMMIT"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        **report,
    }
    os.makedirs(args.output_path, exist_ok=True)
    with open(os.path.join(args.output_path, "report.json.tmp"), "w") as f:
        json.dump(report, f, indent=2)
    os.replace(os.path.join(args.output_path, "report.json.tmp"), os.path.join(args.output_path, "report.json"))
    out = {
        p: {
            "probs": torch.sigmoid(x),
            "logits": x,
            "labels": data[p]["labels"],
            "image_keys": data[p]["image_keys"],
            "source_ids": data[p]["source_ids"],
        }
        for p, x in logits.items()
    }
    torch.save(out, os.path.join(args.output_path, "probs.pt.tmp"))
    os.replace(os.path.join(args.output_path, "probs.pt.tmp"), os.path.join(args.output_path, "probs.pt"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
