"""Preprocess and cache CXR images under PROTOSSL_RAD_CACHE_DIR (node-local: run once on every node that reads them).

Per --dataset, the images of the given splits (all views), cached under the dataset's name. They come from:
- the source dataset's own metadata (a dataset of protossl_rad.datasets.cxr.DATASETS), or
- with --data-manifest, the manifest's images of that dataset (any dataset it lists, e.g. chestx-ray14, which has
  no source dataset class), cached split by split as runs on the manifest load them

    python -m protossl_rad.tools.cache_cxr_images --dataset mimic-cxr /path/to/mimic-cxr
    python -m protossl_rad.tools.cache_cxr_images --data-manifest /path/to/mcrn-v1 \\
        --dataset chestx-ray14 /path/to/chestx-ray14
"""

import argparse

from protossl_rad.datasets.cxr import DATASETS, ManifestCXRDataset, make_dataset, open_data_manifest


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "PATH"),
        help=f"dataset name ({', '.join(DATASETS)}, or one the --data-manifest lists) and full path to its root, "
        "repeat for multiple datasets",
    )
    parser.add_argument("--data-manifest", help="full path to a data manifest: cache its images of the datasets")
    parser.add_argument("--split", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args(argv)
    if not args.dataset:
        parser.error("give at least one --dataset")
    manifest = open_data_manifest(args.data_manifest) if args.data_manifest else None
    known = manifest.datasets if manifest else list(DATASETS)
    for name, _ in args.dataset:
        if name not in known:
            parser.error(f"unknown dataset {name}, expected one of {known}")

    for name, path in args.dataset:
        for split in args.split:
            # caches any images that aren't already cached
            if manifest is None:
                ds = make_dataset(name, dataset_path=path, split=split, build_cache=True)
            elif ((manifest.table["dataset"] == name) & (manifest.table["split"] == split)).any():
                ds = ManifestCXRDataset(manifest=manifest, name=name, dataset_path=path, split=split, build_cache=True)
            else:
                continue  # e.g. chestx-ray14 in a pretraining manifest is all train
            print(f"{name} {split}: {len(ds)} images cached")


if __name__ == "__main__":
    main()
