"""Build or verify a label set (see protossl_rad.datasets.cxr._label_set and docs/label-sets.md).

build: copy the report label export of every dataset (each file checked against its manifest), derive the image
manifest from the copy and the source datasets, and write provenance.json. The label set appears at --out by one
rename once complete; an existing one is never overwritten. Needs a clean git checkout (a job via slurm/submit.sh) so
the recorded commit is the code that ran.

verify: check every file of a label set against its provenance, then re-derive the image manifest and the combined
report labels from its copied export and the given datasets and compare checksums. Exits non-zero on any mismatch.

    python -m protossl_rad.tools.build_label_set build --out DIR \\
        --dataset mimic-cxr /path/to/mimic-cxr --report-labels mimic-cxr /path/to/labels/mimic ...
    python -m protossl_rad.tools.build_label_set verify DIR --dataset mimic-cxr /path/to/mimic-cxr ...
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import protossl_rad
from protossl_rad.datasets.cxr import (
    DATASETS,
    MANIFEST_COLUMNS,
    PRETRAIN_DATASETS,
    PRETRAIN_MIN_SHORT_EDGE,
    PRETRAIN_VIEWS,
    make_pretrain_dataset,
)
from protossl_rad.datasets.cxr._label_set import (
    EXPORT_DIR,
    IMAGES_FILE,
    LABEL_SET_FORMAT,
    PROVENANCE_FILE,
    file_sha256,
    read_provenance,
)
from protossl_rad.datasets.cxr._report_labels import (
    CHEXBERT_LABELS,
    NO_FINDING_CLEARED_BY,
    REPORT_LABELER,
    REPORT_LABELS_VERSION,
    REPORT_SECTIONS,
    build_report_labels,
    get_report_labels,
    read_section_manifest,
    section_dir,
)
from protossl_rad.defines import METADATA_VERSION

SPLITS = ("train", "val", "test")
# where the report label export is produced; its manifests record the commit but not the repo
REPORT_LABELS_UPSTREAM = {
    "repo": "https://github.com/uc-cdis/label-boosted-RAG-for-RRG",
    "code": ["src/labrag/labelers/chexbert.py", "src/labrag/stages/labels.py"],
}
SECTION_FILES = ("labels.csv", "manifest.json")
# the rules the labels are derived by, recorded verbatim so a reader needn't find the code
LABEL_RULES = {
    "labeler": REPORT_LABELER,
    "labels": CHEXBERT_LABELS,
    "sections": list(REPORT_SECTIONS),
    "studies": "every study with a labelled findings or impression section (not the export's findings+impression)",
    "combine": "per label, the first of positive (1), uncertain (-1), negative (0) stated in any section, else blank",
    "no_finding": f"cleared where any of {NO_FINDING_CLEARED_BY} is positive",
    "targets": "binary: positive -> 1; negative, uncertain, not mentioned -> 0",
}


def code_version() -> dict:
    repo = Path(protossl_rad.__file__).resolve().parent.parent

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout

    try:
        return {"commit": git("rev-parse", "HEAD").strip(), "dirty": bool(git("status", "--porcelain").strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def table_bytes(df: pd.DataFrame, index: bool) -> bytes:
    # the csv bytes written and checksummed, so a re-derived table compares byte for byte
    return df.to_csv(index=index, lineterminator="\n").encode()


def table_sha256(df: pd.DataFrame, index: bool) -> str:
    return hashlib.sha256(table_bytes(df, index)).hexdigest()


def derive(dataset_paths: dict[str, str], export_root: Path) -> tuple[pd.DataFrame, dict[str, dict]]:
    """
    :returns: the image manifest and, per dataset, the checksum and size of its combined report labels
    """
    report_labels_paths = {name: str(export_root / DATASETS[name].report_labels_dataset) for name in dataset_paths}
    labels = {}
    for name, path in report_labels_paths.items():
        cls = DATASETS[name]
        fresh = build_report_labels(path, dataset=cls.report_labels_dataset)
        # the datasets filter by the cached table, which must equal a fresh build
        cached = get_report_labels(path, dataset=cls.report_labels_dataset, cache_name=cls.name)
        assert list(fresh.index) == list(cached.index) and np.array_equal(
            fresh.to_numpy(), cached.to_numpy(), equal_nan=True
        ), f"the cached {name} report labels differ from a fresh build"
        labels[name] = {"n_studies": len(fresh), "sha256": table_sha256(fresh.rename_axis("study_id"), index=True)}
    frames = []
    for split in SPLITS:
        # metadata only, no images are read
        ds = make_pretrain_dataset(
            dataset_paths=dataset_paths, report_labels_paths=report_labels_paths, split=split, use_cache=False
        )
        frames.extend(d._df[["image_id", "study_id", "split"]].assign(dataset=d.name) for d in ds.datasets)
    images = pd.concat(frames)[MANIFEST_COLUMNS].sort_values(["dataset", "image_id"]).reset_index(drop=True)
    return images, labels


def counts(images: pd.DataFrame) -> dict:
    out = {}
    for (name, split), g in images.groupby(["dataset", "split"]):
        out.setdefault(name, {})[split] = {"images": len(g), "studies": int(g["study_id"].nunique())}
    return out


def build(args: argparse.Namespace, dataset_paths: dict[str, str]):
    version = code_version()
    if version["dirty"] is not False and not args.allow_dirty:
        raise SystemExit(f"refusing to build: the checkout isn't a clean git tree ({version}), see --allow-dirty")
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists, a label set is never overwritten")
    report_labels = dict(args.report_labels)
    if set(report_labels) != set(dataset_paths):
        raise SystemExit(f"--report-labels must name every --dataset, got {sorted(report_labels)}")
    tmp = out.parent / f".{out.name}.{os.getpid()}.tmp"
    tmp.mkdir(parents=True)

    datasets = {}
    for name, path in dataset_paths.items():
        cls = DATASETS[name]
        export_name = cls.report_labels_dataset
        sections = {}
        for section in REPORT_SECTIONS:
            src = section_dir(report_labels[name], section)
            dst = section_dir(str(tmp / EXPORT_DIR / export_name), section)
            dst.mkdir(parents=True)
            for f in SECTION_FILES:
                shutil.copyfile(src / f, dst / f)
            # checks the copied manifest's config and the copied labels against it
            manifest = read_section_manifest(dst, export_name, section)
            if file_sha256(dst / "labels.csv") != manifest["outputs"]["labels.csv"]:
                raise SystemExit(f"{src}/labels.csv doesn't match its manifest")
            sections[section] = {
                "source": str(src),
                "n_studies": manifest.get("n_studies"),
                "upstream_commit": manifest.get("commit"),
                "finished": manifest.get("finished"),
            }
        datasets[name] = {
            "dataset_path": path,
            "metadata_files": {f: file_sha256(Path(path) / f) for f in cls.metadata_files},
            "report_labels": {"export_dir": f"{EXPORT_DIR}/{export_name}", "sections": sections},
        }

    images, labels = derive(dataset_paths, tmp / EXPORT_DIR)
    (tmp / IMAGES_FILE).write_bytes(table_bytes(images, index=False))
    for name, info in labels.items():
        datasets[name]["report_labels"]["combined"] = info
    files = {str(p.relative_to(tmp)): file_sha256(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
    provenance = {
        "format": LABEL_SET_FORMAT,
        "name": out.name,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "command": sys.argv,
        "code": {
            **version,
            # the commit slurm/job.sh checked out, a cross-check of the git query
            "job_commit": os.environ.get("PROTOSSL_RAD_COMMIT"),
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "filters": {
            "views": list(PRETRAIN_VIEWS),
            "min_short_edge": PRETRAIN_MIN_SHORT_EDGE,
            "metadata_version": METADATA_VERSION,
            "report_labels_version": REPORT_LABELS_VERSION,
        },
        "label_rules": LABEL_RULES,
        "report_labels_upstream": REPORT_LABELS_UPSTREAM,
        "datasets": datasets,
        "counts": counts(images),
        "files": files,
    }
    with open(tmp / PROVENANCE_FILE, "w") as f:
        json.dump(provenance, f, indent=2)
        f.write("\n")
    for p in tmp.rglob("*"):
        if p.is_file():
            p.chmod(0o444)
    os.rename(tmp, out)
    print(json.dumps(provenance["counts"], indent=2))
    print(f"built {out}: {len(images)} images, images.csv sha256 {files[IMAGES_FILE]}")


def verify(args: argparse.Namespace, dataset_paths: dict[str, str]):
    root = Path(args.label_set)
    provenance = read_provenance(root)
    failures = []
    if set(dataset_paths) != set(provenance["datasets"]):
        raise SystemExit(f"--dataset must name exactly {sorted(provenance['datasets'])}")
    for rel, sha in provenance["files"].items():
        if file_sha256(root / rel) != sha:
            failures.append(f"{rel} differs from its recorded checksum")
    for name, path in dataset_paths.items():
        for f, sha in provenance["datasets"][name]["metadata_files"].items():
            if file_sha256(Path(path) / f) != sha:
                failures.append(f"{name} {f} differs from the one the label set was built from")
    current = code_version()
    print(f"built at {provenance['code']['commit']}, verifying at {current['commit']} (dirty: {current['dirty']})")
    images, labels = derive(dataset_paths, root / EXPORT_DIR)
    if table_sha256(images, index=False) != provenance["files"][IMAGES_FILE]:
        failures.append(f"re-derived {IMAGES_FILE} differs ({len(images)} images)")
    for name, info in labels.items():
        if info != provenance["datasets"][name]["report_labels"]["combined"]:
            failures.append(f"re-derived {name} report labels differ: {info}")
    for failure in failures:
        print(f"FAIL: {failure}")
    if failures:
        raise SystemExit(1)
    print(f"{root}: OK, {len(images)} images reproduced")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("build", "verify"):
        p = sub.add_parser(command)
        p.add_argument(
            "--dataset",
            nargs=2,
            action="append",
            required=True,
            metavar=("NAME", "PATH"),
            help=f"pretraining dataset ({', '.join(PRETRAIN_DATASETS)}) and full path to its root, repeat for each",
        )
        if command == "build":
            p.add_argument(
                "--report-labels",
                nargs=2,
                action="append",
                required=True,
                metavar=("NAME", "PATH"),
                help="dataset name and full path to its directory of the report label export, for every --dataset",
            )
            p.add_argument("--out", required=True, help="label set directory to create, must not exist")
            p.add_argument("--allow-dirty", action="store_true", help="build from an unclean checkout (testing)")
        else:
            p.add_argument("label_set", help="full path to the label set directory")
    args = parser.parse_args()
    for name, _ in args.dataset + getattr(args, "report_labels", []):
        if name not in PRETRAIN_DATASETS:
            parser.error(f"{name} is not a pretraining dataset, expected one of {PRETRAIN_DATASETS}")
    dataset_paths = dict(args.dataset)
    build(args, dataset_paths) if args.command == "build" else verify(args, dataset_paths)
