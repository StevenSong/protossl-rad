"""Verify the outputs of a chain of runs against the inputs each recorded, e.g. an experiment's run directories once its
jobs are done:

    python -m protossl_rad.tools.verify_runs <run dir or output file>...

Every stage output in them (protossl_export.pth, embeddings.pt, a probe's report.json) records the sha256 of what it
read: its weights or embeddings, and its data manifest. Each recorded input must be either one of the given outputs
(found by its sha256, wherever the stage read it from, e.g. a node-local copy) or the file still at its recorded path
with that sha256 (the chain's starting points: third-party weights, exports of other experiments). Each data manifest
must still have the recorded provenance.json sha256, data.csv must match it, and so must the label files of the label
set the stage used. Checking every output's direct inputs checks the chain end to end. An adopted export (stage_runs
adopt) records its inputs under old names; the run.json beside it is its record. Re-deriving a manifest from its
source datasets is `protossl_rad.tools.build_data_manifest verify`. Exits non-zero if anything doesn't match.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from protossl_rad.datasets import file_sha256
from protossl_rad.datasets.cxr import open_data_manifest
from protossl_rad.datasets.cxr._manifest_labels import read_raw_labels
from protossl_rad.tools import stage_runs

EXPORT_FILE = "protossl_export.pth"
EMBEDDINGS_FILE = "embeddings.pt"
REPORT_FILE = "report.json"
OUTPUT_FILES = (EXPORT_FILE, EMBEDDINGS_FILE, REPORT_FILE)


def find_outputs(paths: list[str]) -> list[str]:
    found = []
    for path in paths:
        if os.path.isdir(path):
            found += sorted(str(p) for p in Path(path).rglob("*") if p.name in OUTPUT_FILES)
        elif os.path.basename(path) in OUTPUT_FILES:
            found.append(path)
        else:
            raise ValueError(f"{path} is neither a directory nor one of {OUTPUT_FILES}")
    if not found:
        raise ValueError(f"no {OUTPUT_FILES} in {paths}")
    return found


def stage_record(path: str) -> dict:
    """
    :returns: the record of what wrote the output: weights (or embeddings), data manifest, label set, commit, job
    """
    if os.path.basename(path) == REPORT_FILE:
        with open(path) as f:
            report = json.load(f)
        return {
            "pipeline_stage": "probe",
            "inputs": [("embeddings", report["prototype_embeddings"], report["prototype_embeddings_sha256"])],
            "commit": report.get("commit"),
            "slurm_job_id": report.get("slurm_job_id"),
        }
    obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    meta = obj["meta"]
    if "pipeline_stage" not in meta:
        return adopted_record(path)
    # a projection keeps its source's meta and records its own run under "projection"
    record = meta.get("projection", meta)
    return {
        "pipeline_stage": record["pipeline_stage"],
        "inputs": [("weights", record["pretrained_weights"], record["pretrained_weights_sha256"])],
        "data": {k: record[k] for k in ("data_manifest", "data_manifest_sha256", "label_set", "datasets")},
        "commit": record.get("commit"),
        "slurm_job_id": record.get("slurm_job_id"),
    }


def adopted_record(path: str) -> dict:
    # an export from before stage runs records its inputs under old names; stage_runs adopt checked it against the
    # options and inputs in its run.json, which is its record
    run = Path(path).parent / stage_runs.RECORD
    if not run.is_file() or "adopted" not in (record := json.loads(run.read_text())):
        raise KeyError("pipeline_stage")
    options, inputs = record["options"], record["inputs"]
    return {
        "pipeline_stage": f"{options['pipeline_stage']} (adopted)",
        "inputs": [("weights", inputs["pretrained_weights"]["path"], inputs["pretrained_weights"]["sha256"])],
        "data": {
            "data_manifest": options["data_manifest"],
            "data_manifest_sha256": inputs["data_manifest"]["sha256"],
            "label_set": options["labels"],
            "datasets": dict(options["dataset"]),
        },
        "commit": record["commit"],
        "slurm_job_id": record["slurm_job_id"],
    }


class Hashes:
    def __init__(self):
        self._sha256 = {}

    def __call__(self, path: str) -> str:
        path = os.path.realpath(path)
        if path not in self._sha256:
            self._sha256[path] = file_sha256(path)
        return self._sha256[path]


def check_input(path: str, sha256: str, outputs: dict[str, str], hashes: Hashes) -> str:
    """
    :param outputs: sha256 -> path of the given outputs
    :returns: where the input was found, raises if nowhere
    """
    if sha256 in outputs:
        return f"= {outputs[sha256]}"
    if not os.path.isfile(path):
        raise ValueError(f"{path} is gone and no given output has sha256 {sha256}")
    actual = hashes(path)
    if actual != sha256:
        raise ValueError(f"{path} has sha256 {actual}, the stage read {sha256}")
    return "unchanged at its path"


def check_data(data: dict) -> str:
    manifest = open_data_manifest(data["data_manifest"])
    if manifest.sha256 != data["data_manifest_sha256"]:
        raise ValueError(
            f"{manifest.root}/provenance.json has sha256 {manifest.sha256}, "
            f"the stage read {data['data_manifest_sha256']}"
        )
    entry = manifest.label_set(data["label_set"])
    for name, path in data["datasets"].items():
        read_raw_labels(entry, name, manifest_root=manifest.root, dataset_path=path)
    return f"unchanged, label set {data['label_set']}'s files unchanged"


def verify(paths: list[str]) -> list[str]:
    """
    :returns: the problems found, printing each output's checks
    """
    hashes = Hashes()
    found = find_outputs(paths)
    outputs = {hashes(p): p for p in found}
    data_results = {}  # each manifest + label set + dataset paths is checked once: its result or error
    problems = []

    def check_data_once(data: dict) -> str:
        key = json.dumps(data, sort_keys=True)
        if key not in data_results:
            try:
                data_results[key] = check_data(data)
            except Exception as e:
                data_results[key] = e
        if isinstance(data_results[key], Exception):
            raise data_results[key]
        return data_results[key]

    for path in found:
        try:
            record = stage_record(path)
        except KeyError as e:
            problems.append(f"{path}: records no {e}")
            print(f"{path}: FAILED, records no {e}")
            continue
        print(f"{path}: {record['pipeline_stage']}, commit {record['commit']}, job {record['slurm_job_id']}")
        checks = [(kind, p, lambda p=p, s=s: check_input(p, s, outputs, hashes)) for kind, p, s in record["inputs"]]
        if "data" in record:
            checks.append(("data manifest", record["data"]["data_manifest"], lambda: check_data_once(record["data"])))
        for kind, p, check in checks:
            try:
                print(f"  {kind} {p}: {check()}")
            except (ValueError, OSError, KeyError) as e:
                problems.append(f"{path}: {kind} {p}: {e}")
                print(f"  {kind} {p}: FAILED, {e}")
    return problems


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="run directories or output files, full paths")
    args = parser.parse_args(argv)
    try:
        problems = verify(args.paths)
    except ValueError as e:  # no outputs to verify
        parser.error(str(e))
    if problems:
        print(f"{len(problems)} problem(s):", *problems, sep="\n", file=sys.stderr)
        sys.exit(1)
    print("verified: every output's inputs match what it recorded")


if __name__ == "__main__":
    main()
