"""Frozen downstream transfer of a pretrained prototype bank (protossl_rad.downstream.run_frozen): ProtoSSL's ECG
pipeline without fine-tuning, pila for a ProtoSSL MCR export and rila for a SupProto MCR (pushed) export. On the
downstream training images: assign --n-prototypes-per-label prototypes to each label by effect size, push them
class-restricted; then a logistic regression probe on the pushed prototypes' activations (L2 picked on val), scored on
test with patient-bootstrap intervals. Frontal images only, as in pretraining. One GPU:

    python -m protossl_rad.tools.downstream_frozen --output-dir <empty dir> \\
        --pretrained <protossl-vit-v1 export> --pretrained-sha256 <its sha256> \\
        --dataset <downstream dataset name> <its root>
"""

import argparse
import os

import torch

from protossl_rad.datasets.cxr import DOWNSTREAM_DATASETS, PRETRAIN_VIEWS, make_dataset
from protossl_rad.datasets.cxr._label_set import file_sha256
from protossl_rad.downstream import preprocessing_transform, run_frozen
from protossl_rad.downstream._frozen import PARTS
from protossl_rad.models import load_pretrained

# ProtoSSL's ECG experiments (configs/target-guided-14ppl.yaml)
N_PROTOTYPES_PER_LABEL = 14


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, help="must not exist or be empty")
    parser.add_argument("--pretrained", required=True, help="full path to a protossl-vit-v1 export")
    parser.add_argument("--pretrained-sha256", required=True)
    parser.add_argument(
        "--dataset", nargs=2, metavar=("NAME", "PATH"), required=True, help="downstream dataset and its root"
    )
    parser.add_argument("--label-subset", nargs="+", help="labels to transfer to, in this order (default: all)")
    parser.add_argument("--n-prototypes-per-label", type=int, default=N_PROTOTYPES_PER_LABEL)
    parser.add_argument("--seed", type=int, default=0, help="negative resampling of the assignment, bootstrap")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=256, help="prototypes matched at once")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    name, root = args.dataset
    if name not in DOWNSTREAM_DATASETS:
        raise ValueError(f"{name} is not a downstream dataset, expected one of {DOWNSTREAM_DATASETS}")
    if os.path.isdir(args.output_dir) and os.listdir(args.output_dir):
        raise ValueError(f"{args.output_dir} is not empty")
    if file_sha256(args.pretrained) != args.pretrained_sha256:
        raise ValueError(f"{args.pretrained} doesn't have sha256 {args.pretrained_sha256}")
    backbone, bank, info = load_pretrained(args.pretrained, chunk_size=args.chunk_size)
    transform = preprocessing_transform(info["preprocessing"])
    datasets = {
        part: make_dataset(
            name,
            dataset_path=root,
            split=part,
            views=PRETRAIN_VIEWS,
            transform=transform,
            **({} if args.label_subset is None else {"label_subset": args.label_subset}),
        )
        for part in PARTS
    }
    label_names = list(datasets["train"].label_names)
    for part, dataset in datasets.items():
        if list(dataset.label_names) != label_names:
            raise ValueError(f"{name} {part} has labels {dataset.label_names}, train has {label_names}")
    run_frozen(
        backbone=backbone,
        bank=bank,
        datasets=datasets,
        label_names=label_names,
        n_per_label=args.n_prototypes_per_label,
        output_dir=args.output_dir,
        device=torch.device(args.device),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        n_boot=args.bootstrap,
        meta={
            "dataset": name,
            "dataset_path": root,
            "pretrained": args.pretrained,
            "pretrained_sha256": args.pretrained_sha256,
            "pretrained_meta_objective": info["meta"].get("objective"),
            "commit": os.environ.get("PROTOSSL_RAD_COMMIT"),
            "seed": args.seed,
        },
    )


if __name__ == "__main__":
    main()
