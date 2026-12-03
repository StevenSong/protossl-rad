import argparse

from protossl_rad.datasets.cxr import DATASETS, get_report_labels, make_dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess and cache CXR images for the given datasets")
    parser.add_argument(
        "--dataset",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "PATH"),
        help=f"dataset name ({', '.join(DATASETS)}) and full path to its root, repeat for multiple datasets",
    )
    parser.add_argument("--split", nargs="+", default=["train", "val", "test"])
    parser.add_argument(
        "--report-labels",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "PATH"),
        help="dataset name and full path to its directory of the report label export, repeat for multiple datasets",
    )
    args = parser.parse_args()
    if not args.dataset and not args.report_labels:
        parser.error("give at least one --dataset or --report-labels")
    for name, _ in args.dataset + args.report_labels:
        if name not in DATASETS:
            parser.error(f"unknown dataset {name}, expected one of {list(DATASETS)}")
    for name, _ in args.report_labels:
        if DATASETS[name].report_labels_dataset is None:
            parser.error(f"{name} has no report labels")

    for name, path in args.dataset:
        for split in args.split:
            # caches any images that aren't already cached
            ds = make_dataset(name, dataset_path=path, split=split, build_cache=True)
            print(f"{name} {split}: {len(ds)} images cached")
    for name, path in args.report_labels:
        # the combined section labels, cached so jobs don't re-read the export
        cls = DATASETS[name]
        labels = get_report_labels(path, dataset=cls.report_labels_dataset, cache_name=cls.name)
        print(f"{name}: report labels of {len(labels)} studies cached")
