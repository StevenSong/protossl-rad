"""Write the image manifest of a pretraining image set (see protossl_rad.datasets.cxr._image_manifest): every image of
the given datasets, over all splits, that passes the pretraining filters (frontal views, min short edge) and, with
--report-labels, belongs to a study with a labelled findings or impression section. Runs given the manifest
(make_pretrain_dataset(image_manifest=...)) see exactly these images.
"""

import argparse
import hashlib
import os

import pandas as pd

from protossl_rad.datasets.cxr import DATASETS, MANIFEST_COLUMNS, PRETRAIN_DATASETS, make_pretrain_dataset

SPLITS = ("train", "val", "test")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset",
        nargs=2,
        action="append",
        required=True,
        metavar=("NAME", "PATH"),
        help=f"pretraining dataset name ({', '.join(PRETRAIN_DATASETS)}) and full path to its root, repeat for each",
    )
    parser.add_argument(
        "--report-labels",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "PATH"),
        help="dataset name and full path to its directory of the report label export, for every --dataset or none",
    )
    parser.add_argument("--out", required=True, help="manifest csv to write, must not exist")
    args = parser.parse_args()
    if os.path.exists(args.out):
        parser.error(f"{args.out} exists, a manifest is never overwritten")
    for name, _ in args.dataset + args.report_labels:
        if name not in DATASETS:
            parser.error(f"unknown dataset {name}, expected one of {list(DATASETS)}")

    dataset_paths = dict(args.dataset)
    report_labels_paths = dict(args.report_labels) or None
    frames = []
    for split in SPLITS:
        # metadata only, no images are read
        ds = make_pretrain_dataset(
            dataset_paths=dataset_paths, report_labels_paths=report_labels_paths, split=split, use_cache=False
        )
        for d in ds.datasets:
            frames.append(d._df[["image_id", "study_id", "split"]].assign(dataset=d.name))
    manifest = pd.concat(frames)[MANIFEST_COLUMNS].sort_values(["dataset", "image_id"]).reset_index(drop=True)

    tmp = f"{args.out}.{os.getpid()}.tmp"
    manifest.to_csv(tmp, index=False)
    os.replace(tmp, args.out)
    counts = manifest.groupby(["dataset", "split"]).agg(images=("image_id", "size"), studies=("study_id", "nunique"))
    print(counts.to_string())
    with open(args.out, "rb") as f:
        print(f"wrote {len(manifest)} images to {args.out}, sha256 {hashlib.sha256(f.read()).hexdigest()}")
