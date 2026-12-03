"""Check the CXR image cache under PROTOSSL_RAD_CACHE_DIR is complete and current for the given datasets, without
writing to it (works on a read-only copy). Exits non-zero if any dataset fails.

Per dataset, over all splits and views (what cache_cxr_images builds), and per --report-labels dataset that its
combined report labels are a cache hit:
- its parsed metadata table is a cache hit (otherwise every job would re-read the image headers)
- every image is cached and no partial files are left
- a random sample of cached images equals a fresh preprocess of the source
and prints a digest of the cached files' paths and sizes: equal digests on two hosts mean equal copies.
"""

import argparse
import os

from protossl_rad.datasets import check_image_cache, metadata_build_disabled
from protossl_rad.datasets.cxr import DATASETS, get_report_labels, make_dataset
from protossl_rad.defines import CACHE_DIR

SPLITS = ("train", "val", "test")


def _show(title: str, items: list[str], n: int = 5):
    print(f"  {title}: {len(items)}")
    for item in items[:n]:
        print(f"    {item}")


def check_dataset(name: str, path: str, n_sample: int, seed: int, num_workers: int) -> bool:
    print(f"{name} ({path})")
    rel_paths = []
    try:
        with metadata_build_disabled():
            for split in SPLITS:
                ds = make_dataset(name, dataset_path=path, split=split, use_cache=False)
                rel_paths.extend(ds._df["rel_path"])
                reader = ds.images.reader
    except FileNotFoundError as e:
        print(f"  FAIL: {e}")
        return False
    report = check_image_cache(
        name=name,
        dataset_path=path,
        rel_paths=rel_paths,
        reader=reader,
        n_sample=n_sample,
        seed=seed,
        num_workers=num_workers,
    )
    print(f"  cache {report.root}: {report.n_expected} images expected")
    _show("missing", report.missing)
    _show("partial (.tmp.png)", report.tmp_files)
    _show("extra (not expected, harmless)", report.extra)
    _show(f"differing from source (of {report.n_sampled} sampled)", report.mismatched)
    print(f"  digest {report.digest}")
    print(f"  {'OK' if report.ok else 'FAIL'}")
    return report.ok


def check_report_labels(name: str, path: str) -> bool:
    print(f"{name} report labels ({path})")
    cls = DATASETS[name]
    try:
        with metadata_build_disabled():
            labels = get_report_labels(path, dataset=cls.report_labels_dataset, cache_name=cls.name)
    except FileNotFoundError as e:
        print(f"  FAIL: {e}")
        return False
    print(f"  {len(labels)} studies\n  OK")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "PATH"),
        help=f"dataset name ({', '.join(DATASETS)}) and full path to its root, repeat for multiple datasets",
    )
    parser.add_argument("--sample", type=int, default=2000, help="images per dataset to re-derive from source")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--report-labels",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "PATH"),
        help="dataset name and full path to its directory of the report label export, repeat for multiple datasets",
    )
    # one per physical core of the job's CPU share (Slurm doesn't confine jobs), else of the host
    ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2))
    parser.add_argument("--num-workers", type=int, default=max(1, ncpu // 2))
    args = parser.parse_args()
    if not args.dataset and not args.report_labels:
        parser.error("give at least one --dataset or --report-labels")
    for name, _ in args.dataset + args.report_labels:
        if name not in DATASETS:
            parser.error(f"unknown dataset {name}, expected one of {list(DATASETS)}")
    for name, _ in args.report_labels:
        if DATASETS[name].report_labels_dataset is None:
            parser.error(f"{name} has no report labels")

    print(f"cache dir {CACHE_DIR}")
    results = [check_dataset(name, path, args.sample, args.seed, args.num_workers) for name, path in args.dataset]
    results += [check_report_labels(name, path) for name, path in args.report_labels]
    if not all(results):
        raise SystemExit(1)
    print("all OK")
