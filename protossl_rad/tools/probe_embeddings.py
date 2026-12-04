"""The linear probe on a compute-embeddings stage's embeddings.pt (as ProtoSSL's scripts/_linear_probe.py +
_eval_probs_bootstrapped.py): one logistic regression per label on the standardized train embeddings, the L2 weight
picked by val macro AUROC (ProtoSSL: a fixed C), scored on test with AUROC / AUPRC per label and macro and 95%
patient-bootstrap intervals (ProtoSSL: a per-label image bootstrap).

    python -m protossl_rad.tools.probe_embeddings --prototype-embeddings <embeddings.pt> --output-path <empty dir>

writes report.json (and prints it) and probs.pt (test part -> (N, C) probabilities, its image_keys and labels).
"""

import argparse
import json
import os

import torch

from protossl_rad.downstream import probe
from protossl_rad.probing import L2_GRID


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prototype-embeddings", required=True, help="full path to a compute-embeddings embeddings.pt")
    parser.add_argument("--output-path", required=True, help="directory, must not exist or be empty")
    parser.add_argument("--random-seed", type=int, default=0, help="the bootstrap's")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--l2", type=float, nargs="+", default=list(L2_GRID), help="L2 weights to pick from on val")
    parser.add_argument("--device", default="cpu", help="where the probes are fit")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if os.path.isdir(args.output_path) and os.listdir(args.output_path):
        raise FileExistsError(f"{args.output_path} is not empty")
    data = torch.load(args.prototype_embeddings, map_location="cpu", weights_only=True)
    parts = [p for p in ("train", "val", "test") if p in data]
    missing = {"train", "val", "test"} - set(parts)
    if missing - ({"val"} if len(args.l2) == 1 else set()):
        raise ValueError(f"{args.prototype_embeddings} has no {sorted(missing)} part")
    report, probs = probe(
        {p: data[p]["embeddings"] for p in parts},
        {p: data[p]["labels"] for p in parts},
        {p: data[p]["source_ids"] for p in parts},
        data["label_names"],
        l2_grid=args.l2,
        n_boot=args.n_boot,
        seed=args.random_seed,
        device=args.device,
    )
    report = {
        "prototype_embeddings": os.path.abspath(args.prototype_embeddings),
        "label_names": data["label_names"],
        "n_images": {p: len(data[p]["labels"]) for p in parts},
        "embeddings_meta": data["meta"],
        "commit": os.environ.get("PROTOSSL_RAD_COMMIT"),
        **report,
    }
    os.makedirs(args.output_path, exist_ok=True)
    with open(os.path.join(args.output_path, "report.json.tmp"), "w") as f:
        json.dump(report, f, indent=2)
    os.replace(os.path.join(args.output_path, "report.json.tmp"), os.path.join(args.output_path, "report.json"))
    out = {p: {"probs": probs[p], "labels": data[p]["labels"], "image_keys": data[p]["image_keys"]} for p in probs}
    torch.save(out, os.path.join(args.output_path, "probs.pt.tmp"))
    os.replace(os.path.join(args.output_path, "probs.pt.tmp"), os.path.join(args.output_path, "probs.pt"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
