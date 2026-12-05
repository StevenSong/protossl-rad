"""Stage runs: where each pipeline stage's published outputs live, and when a stage is skipped. As ProtoSSL's ECG
archive, under PROTOSSL_RAD_SHARED_ROOT/runs/:

    seed<seed>/<dataset>/<experiment>/<stage>/
        v<N>-<job id>/              one run of the stage: its outputs and run.json
        latest -> v<N>-<job id>     the last run that finished

<dataset> is the data the experiment's stages read: "pretrain" (the pretraining manifest) or a downstream dataset, with
a training subset as a suffix (brax-256). <experiment> e.g. supproto-mcr, protossl-mcr-pila. slurm/trainer.sh and
slurm/ila.sh run each stage between `begin` and `finish`:

    python -m protossl_rad.tools.stage_runs begin <stage dir> <module> <its options, without the output option>

prints "skip <latest's dir>" when latest's run.json has the same options and every input still has the recorded
sha256 (inputs: the weights or embeddings file, the data manifest's provenance.json). The commit isn't compared, so a
stage that ran at an older commit is reused. Otherwise makes the next version, v<N+1>-<job id>, and prints "run
<its dir>": the options changed, or an input did (e.g. an earlier stage ran again; its outputs are read through its
latest/), or the stage never finished.

    python -m protossl_rad.tools.stage_runs finish <version dir>

once the stage's outputs are published into the version dir: writes run.json (begin's record + each output's sha256)
and points latest at the version. A run that fails keeps what it published, without run.json, and latest stays.

    python -m protossl_rad.tools.stage_runs adopt <stage dir> --job-id <id> --file <src> <name>... -- <module> <options>

one-time: publishes an export from before stage runs as the stage's v1-<job id>, after checking that it was trained
with these options (experiments/adopt-supproto-mcr.sh).
"""

import argparse
import datetime
import json
import os
import re
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from protossl_rad import trainer
from protossl_rad.datasets import file_sha256
from protossl_rad.datasets.cxr import open_data_manifest
from protossl_rad.datasets.cxr._data_manifest import PROVENANCE_FILE
from protossl_rad.supproto import EXPORT_NAME
from protossl_rad.tools import probe_embeddings

RECORD = "run.json"
PENDING = ".run.json.pending"
LATEST = "latest"
# each stage module's parser and output option (filled in by the caller, not part of a stage's options)
MODULES = {
    "protossl_rad.trainer": (trainer.parse_args, "output_dir"),
    "protossl_rad.tools.probe_embeddings": (probe_embeddings.parse_args, "output_path"),
}
# each module's inputs: option -> what to hash
INPUTS = {
    "protossl_rad.trainer": {"pretrained_weights": "file", "data_manifest": "data_manifest"},
    "protossl_rad.tools.probe_embeddings": {"prototype_embeddings": "file"},
}
VERSION = re.compile(r"^v(\d+)-(.+)$")


def stage_options(module: str, options: list[str]) -> dict:
    """the stage's parsed options, defaults filled in, without the output option: what a run is compared on"""
    if module not in MODULES:
        raise ValueError(f"unknown stage module {module}, expected one of {sorted(MODULES)}")
    parse_args, output = MODULES[module]
    parsed = vars(parse_args([*options, f"--{output.replace('_', '-')}", "-"]))
    del parsed[output]
    return json.loads(json.dumps(parsed))  # as it reads back from run.json (tuples -> lists)


def input_records(module: str, options: dict) -> dict:
    records = {}
    for name, kind in INPUTS[module].items():
        path = options[name]
        hashed = os.path.join(path, PROVENANCE_FILE) if kind == "data_manifest" else path
        records[name] = {"path": path, "realpath": os.path.realpath(hashed), "sha256": file_sha256(hashed)}
    return records


def read_record(version: Path) -> dict | None:
    path = version / RECORD
    return json.loads(path.read_text()) if path.is_file() else None


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, obj: dict, read_only: bool) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    if read_only:
        tmp.chmod(0o444)
    os.replace(tmp, path)


def _next_version(stage_dir: Path, job_id: str) -> Path:
    stage_dir.mkdir(parents=True, exist_ok=True)
    while True:
        numbers = [int(m.group(1)) for p in stage_dir.iterdir() if (m := VERSION.match(p.name))]
        version = stage_dir / f"v{max(numbers, default=0) + 1}-{job_id}"
        try:
            version.mkdir()
            return version
        except FileExistsError:  # another job took the number
            continue


def _point_latest(version: Path) -> None:
    tmp = version.parent / f".{LATEST}.{version.name}"
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(version.name)
    os.replace(tmp, version.parent / LATEST)


def begin(stage_dir: Path, module: str, options: list[str], job_id: str) -> tuple[str, Path]:
    """
    :returns: ("skip", latest's version dir) or ("run", the new version dir)
    """
    parsed = stage_options(module, options)
    inputs = input_records(module, parsed)
    latest = stage_dir / LATEST
    record = read_record(latest) if latest.is_dir() else None
    if (
        record is not None
        and record["module"] == module
        and record["options"] == parsed
        and {k: v["sha256"] for k, v in record["inputs"].items()} == {k: v["sha256"] for k, v in inputs.items()}
    ):
        return "skip", latest.resolve()
    version = _next_version(stage_dir, job_id)
    pending = {
        "module": module,
        "options": parsed,
        "inputs": inputs,
        "commit": os.environ.get("PROTOSSL_RAD_COMMIT"),
        "slurm_job_id": job_id,
        "started": _now(),
    }
    _write_json(version / PENDING, pending, read_only=False)
    return "run", version


def output_records(version: Path) -> dict:
    files = sorted(p for p in version.iterdir() if p.is_file() and not p.name.startswith(".") and p.name != RECORD)
    if not files:
        raise ValueError(f"{version} has no outputs")
    return {p.name: file_sha256(p) for p in files}


def finish(version: Path) -> dict:
    pending = version / PENDING
    if not pending.is_file():
        raise ValueError(f"{version} has no {PENDING}: not begun, or finished already")
    record = {**json.loads(pending.read_text()), "finished": _now(), "outputs": output_records(version)}
    _write_json(version / RECORD, record, read_only=True)
    pending.unlink()
    _point_latest(version)
    return record


def check_adoptable(export: str, options: dict, inputs: dict) -> None:
    """
    an export from before stage runs (SupProto MCR's 31564, at 1fdefa9) was trained as learn-prototypes-supervised
    with these options: same DINOv2 weights, the data manifest's image set and labels, the same training config
    """
    if options["pipeline_stage"] != "learn-prototypes-supervised":
        raise ValueError(f"adopt takes learn-prototypes-supervised exports, got {options['pipeline_stage']}")
    meta = torch.load(export, map_location="cpu", weights_only=True, mmap=True)["meta"]
    problems = []

    def expect(what, recorded, expected):
        if recorded != expected:
            problems.append(f"{what}: {export} has {recorded}, the options give {expected}")

    expect("objective", meta.get("objective"), "supproto")
    expect("projected", trainer._is_projected(meta), False)
    # 31564 recorded its weights as "pretrained" and its images as the label set's images.csv sha256
    expect(
        "weights sha256",
        meta.get("pretrained_weights_sha256", meta.get("pretrained_sha256")),
        inputs["pretrained_weights"]["sha256"],
    )
    manifest = open_data_manifest(options["data_manifest"])
    expect(
        "image set", meta.get("image_set_sha256", meta.get("label_set_images_sha256")), manifest.image_set_sha256
    )
    label_names = options["label_subset"] or manifest.label_set(options["labels"])["label_names"]
    expect("label names", meta.get("label_names"), label_names)
    expect(
        "prototypes per label",
        meta.get("n_prototypes_per_label"),
        options["n_prototypes_per_label"] or trainer.SUPPROTO_PROTOTYPES_PER_LABEL,
    )
    expect("train config", meta.get("train_config"), asdict(trainer.learn_config(argparse.Namespace(**options))))
    if options["train_subset"] is not None or meta.get("train_subset") is not None:
        expect("train subset", meta.get("train_subset"), options["train_subset"])
    if problems:
        raise ValueError("not adoptable:\n  " + "\n  ".join(problems))


def adopt(stage_dir: Path, module: str, options: list[str], job_id: str, files: list[tuple[str, str]]) -> dict:
    """
    :param files: (source path, name in the version dir); one must be named the stage's export
    """
    if module != "protossl_rad.trainer":
        raise ValueError(f"adopt takes trainer stages, got {module}")
    if stage_dir.exists() and any(stage_dir.iterdir()):
        raise FileExistsError(f"{stage_dir} has runs already")
    sources = {name: src for src, name in files}
    if EXPORT_NAME not in sources:
        raise ValueError(f"no --file named {EXPORT_NAME}")
    parsed = stage_options(module, options)
    inputs = input_records(module, parsed)
    check_adoptable(sources[EXPORT_NAME], parsed, inputs)
    meta = torch.load(sources[EXPORT_NAME], map_location="cpu", weights_only=True, mmap=True)["meta"]
    stage_dir.mkdir(parents=True, exist_ok=True)
    version = stage_dir / f"v1-{job_id}"
    version.mkdir()
    for name, src in sources.items():
        tmp = version / f".{name}.tmp"
        shutil.copyfile(src, tmp)
        tmp.chmod(0o444)
        os.replace(tmp, version / name)
    outputs = output_records(version)
    for name, src in sources.items():
        if file_sha256(src) != outputs[name]:
            raise ValueError(f"{version / name} differs from {src} after copying")
    record = {
        "module": module,
        "options": parsed,
        "inputs": inputs,
        "commit": meta.get("commit"),
        "slurm_job_id": job_id,
        "adopted": {
            "from": {name: os.path.abspath(src) for name, src in sources.items()},
            "commit": os.environ.get("PROTOSSL_RAD_COMMIT"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "at": _now(),
            "note": "trained before stage runs: its export's meta has the old names, the data was the label set "
            "with the data manifest's image set and labels; the manifest orders its rows differently, so a rerun "
            "at the same seed draws other batches",
        },
        "outputs": outputs,
    }
    _write_json(version / RECORD, record, read_only=True)
    _point_latest(version)
    return record


def main(argv: list[str] | None = None) -> None:
    # the stage's own options pass through untouched, after the module (begin) or after "--" (adopt)
    argv = sys.argv[1:] if argv is None else argv
    command, rest = (argv[0], argv[1:]) if argv else (None, [])
    if command == "begin" and len(rest) >= 2:
        job_id = os.environ.get("SLURM_JOB_ID")
        if not job_id:
            raise SystemExit("begin runs in a Slurm job (SLURM_JOB_ID names the version)")
        action, path = begin(Path(rest[0]), rest[1], rest[2:], job_id)
        print(action, path)
    elif command == "finish" and len(rest) == 1:
        record = finish(Path(rest[0]))
        print(f"finished {rest[0]}: {', '.join(record['outputs'])}")
    elif command == "adopt" and "--" in rest and len(rest) > rest.index("--") + 1:
        split = rest.index("--")
        parser = argparse.ArgumentParser(prog="stage_runs adopt")
        parser.add_argument("stage_dir", type=Path)
        parser.add_argument("--job-id", required=True, help="the job that trained it")
        parser.add_argument("--file", nargs=2, action="append", required=True, metavar=("SRC", "NAME"))
        args = parser.parse_args(rest[:split])
        record = adopt(args.stage_dir, rest[split + 1], rest[split + 2 :], args.job_id, args.file)
        print(json.dumps(record, indent=2))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
