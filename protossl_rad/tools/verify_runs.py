"""Verify the outputs of a chain of runs against the inputs each recorded, e.g. an experiment's run directories once its
jobs are done:

    python -m protossl_rad.tools.verify_runs <run dir or output file>...

Every stage output in them (protossl_export.pth, embeddings.pt, a probe's report.json, a checkpoint selection's
selection.json) records the sha256 of what it read: its weights or embeddings (a selection: every candidate's export and
probe files), and its data manifest. A selection's protossl_export.pth is the copy of the export it chose. Each recorded
input must be either one of the given outputs (found by its sha256, wherever the stage read it from, e.g. a node-local
copy) or the file still at its recorded path with that sha256 (the chain's starting points: third-party weights, exports
of other experiments). An input read through a latest/ that has moved on since fails, as it should for a chain of latest
dirs; to verify an older version, give the version dirs it read. Each data manifest must still have the recorded
provenance.json sha256, data.csv must match it, and so must the label files of the label set the stage used, if any.
Checking every output's direct inputs checks the chain end to end. Re-deriving a manifest from its source datasets is
`protossl_rad.tools.build_data_manifest verify`. Exits non-zero if anything doesn't match.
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

EXPORT_FILE = "protossl_export.pth"
EMBEDDINGS_FILE = "embeddings.pt"
REPORT_FILE = "report.json"
SELECTION_FILE = "selection.json"
OUTPUT_FILES = (EXPORT_FILE, EMBEDDINGS_FILE, REPORT_FILE, SELECTION_FILE)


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
    selection = os.path.join(os.path.dirname(path), SELECTION_FILE)
    if os.path.basename(path) == SELECTION_FILE:
        with open(path) as f:
            s = json.load(f)
        inputs = []
        for c in s["inputs"]:
            inputs.append((f"{c['name']} export", c["export_realpath"], c["export_sha256"]))
            for ls, probe in c["probes"].items():
                for f in ("report.json", "probs.pt"):
                    # the version it read, also if the probe was given as a latest/ that moved on since
                    path = os.path.join(probe["realpath"], f)
                    inputs.append((f"{c['name']} {ls} probe", path, probe[f"{f}_sha256"]))
        return {"pipeline_stage": "select-checkpoint", "inputs": inputs, **_job(s)}
    if os.path.basename(path) == EXPORT_FILE and os.path.isfile(selection):
        # the chosen export, copied: the stage that wrote it is the selection
        with open(selection) as f:
            s = json.load(f)
        chosen = [("chosen export", s["chosen_export"], s["chosen_export_sha256"])]
        return {"pipeline_stage": f"select-checkpoint (copy of {s['chosen']})", "inputs": chosen, **_job(s)}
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
    # a projection keeps its source's meta and records its own run under "projection"
    record = meta.get("projection", meta)
    return {
        "pipeline_stage": record["pipeline_stage"],
        "inputs": [("weights", record["pretrained_weights"], record["pretrained_weights_sha256"])],
        "data": {k: record[k] for k in ("data_manifest", "data_manifest_sha256", "label_set", "datasets")},
        "commit": record.get("commit"),
        "slurm_job_id": record.get("slurm_job_id"),
    }


def _job(record: dict) -> dict:
    return {"commit": record.get("commit"), "slurm_job_id": record.get("slurm_job_id")}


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
    if data["label_set"] is None:  # an image-only stage (ProtoSSL MCR)
        return "unchanged, no label set"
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
