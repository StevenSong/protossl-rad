"""Stage runs: where each pipeline stage's published outputs live, and when a stage is skipped. As ProtoSSL's ECG
archive, under PROTOSSL_RAD_SHARED_ROOT/runs/:

    seed<seed>/<dataset>/<experiment>/<stage>/
        v<N>-<job id>/              one run of the stage: its outputs and run.json
        latest -> v<N>-<job id>     the last run that finished

<dataset> is the data the experiment's stages read: "pretrain" (the pretraining manifest) or a downstream dataset, with
a training subset as a suffix (brax-256). <experiment> e.g. supproto-mcr, protossl-mcr-pila. slurm/trainer.sh and
slurm/ila.sh run each stage between `begin` and `finish`:

    python -m protossl_rad.tools.stage_runs begin <stage dir> <module> <its options, without the output option>

prints "skip <latest's dir>" when latest's run.json has the same options, every input still has the recorded
sha256 (inputs: the weights or embeddings file, the data manifest's provenance.json; select-checkpoint: every
candidate's export and probe files), and the code is the same: the
git objects of CODE_PATHS at PROTOSSL_RAD_COMMIT, so a change to the package or its locked dependencies runs the
stage again, one to docs/, experiments/ or slurm/ doesn't. Otherwise makes the next version, v<N+1>-<job id>, and
prints "run <its dir>": the options changed, an input did (e.g. an earlier stage ran again; its outputs are read
through its latest/), the code did, or the stage never finished. Stages that aren't protossl_rad modules (ProtoSSL
MCR, dinov2-protossl) call begin_resolved with their own resolved options, inputs (file_input, data_manifest_input)
and code_fingerprint, then `finish`.

    python -m protossl_rad.tools.stage_runs finish <version dir>

once the stage's outputs are published into the version dir: writes run.json (begin's record + each output's sha256)
and points latest at the version. A run that fails keeps what it published, without run.json, and latest stays.
"""

import datetime
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from protossl_rad import trainer
from protossl_rad.datasets import file_sha256
from protossl_rad.datasets.cxr._data_manifest import PROVENANCE_FILE
from protossl_rad.tools import probe_embeddings, select_checkpoint

RECORD = "run.json"
PENDING = ".run.json.pending"
LATEST = "latest"
# each stage module's parser and output option (filled in by the caller, not part of a stage's options)
MODULES = {
    "protossl_rad.trainer": (trainer.parse_args, "output_dir"),
    "protossl_rad.tools.probe_embeddings": (probe_embeddings.parse_args, "output_path"),
    "protossl_rad.tools.select_checkpoint": (select_checkpoint.parse_args, "output_path"),
}
# each module's inputs: option -> what to hash, or a function of the parsed options -> input name -> file to hash
INPUTS = {
    "protossl_rad.trainer": {"pretrained_weights": "file", "data_manifest": "data_manifest"},
    "protossl_rad.tools.probe_embeddings": {"prototype_embeddings": "file"},
    "protossl_rad.tools.select_checkpoint": select_checkpoint.input_files,
}
VERSION = re.compile(r"^v(\d+)-(.+)$")
# what a stage of this repo computes depends on: the package and its locked dependencies
REPO = Path(__file__).resolve().parents[2]
CODE_PATHS = ("protossl_rad", "pyproject.toml", "uv.lock")


def stage_options(module: str, options: list[str]) -> dict:
    """the stage's parsed options, defaults filled in, without the output option: what a run is compared on"""
    if module not in MODULES:
        raise ValueError(f"unknown stage module {module}, expected one of {sorted(MODULES)}")
    parse_args, output = MODULES[module]
    parsed = vars(parse_args([*options, f"--{output.replace('_', '-')}", "-"]))
    del parsed[output]
    return json.loads(json.dumps(parsed))  # as it reads back from run.json (tuples -> lists)


def file_input(path: str) -> dict:
    """an input file's record: the path as given, where it resolved to, its sha256"""
    return {"path": path, "realpath": os.path.realpath(path), "sha256": file_sha256(path)}


def data_manifest_input(root: str) -> dict:
    """a data manifest's record: its root as given, its provenance.json resolved, that file's sha256"""
    provenance = os.path.join(root, PROVENANCE_FILE)
    return {"path": root, "realpath": os.path.realpath(provenance), "sha256": file_sha256(provenance)}


def input_records(module: str, options: dict) -> dict:
    spec = INPUTS[module]
    if callable(spec):
        return {name: file_input(path) for name, path in spec(options).items()}
    make = {"file": file_input, "data_manifest": data_manifest_input}
    return {name: make[kind](options[name]) for name, kind in spec.items()}


def code_fingerprint(repo: Path, commit: str, paths: tuple[str, ...]) -> dict:
    """
    :returns: path -> its git object (tree or blob) at the commit; equal when none of them changed between commits
    """
    return {
        path: subprocess.run(
            ["git", "-C", str(repo), "rev-parse", f"{commit}:{path}"], check=True, capture_output=True, text=True
        ).stdout.strip()
        for path in paths
    }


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


def begin(stage_dir: Path, module: str, options: list[str], job_id: str, commit: str, code: dict) -> tuple[str, Path]:
    """a stage of a protossl_rad module (MODULES), from its command-line options"""
    parsed = stage_options(module, options)
    return begin_resolved(stage_dir, module, parsed, input_records(module, parsed), job_id, commit, code)


def begin_resolved(
    stage_dir: Path, module: str, options: dict, inputs: dict, job_id: str, commit: str, code: dict
) -> tuple[str, Path]:
    """
    :param options: everything the stage's outputs depend on but its inputs and code, JSON-serializable
    :param inputs: name -> file_input or data_manifest_input
    :param commit: the commit the stage runs at, recorded
    :param code: code_fingerprint at that commit, compared
    :returns: ("skip", latest's version dir) or ("run", the new version dir)
    """
    if not code:
        raise ValueError("no code fingerprint")
    options = json.loads(json.dumps(options))  # as it reads back from run.json
    latest = stage_dir / LATEST
    record = read_record(latest) if latest.is_dir() else None
    if (
        record is not None
        and record["module"] == module
        and record["options"] == options
        and {k: v["sha256"] for k, v in record["inputs"].items()} == {k: v["sha256"] for k, v in inputs.items()}
        and record.get("code") == code
    ):
        return "skip", latest.resolve()
    version = _next_version(stage_dir, job_id)
    pending = {
        "module": module,
        "options": options,
        "inputs": inputs,
        "commit": commit,
        "code": code,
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


def main(argv: list[str] | None = None) -> None:
    # the stage's own options pass through untouched, after the module
    argv = sys.argv[1:] if argv is None else argv
    command, rest = (argv[0], argv[1:]) if argv else (None, [])
    if command == "begin" and len(rest) >= 2:
        job_id = os.environ.get("SLURM_JOB_ID")
        if not job_id:
            raise SystemExit("begin runs in a Slurm job (SLURM_JOB_ID names the version)")
        commit = os.environ.get("PROTOSSL_RAD_COMMIT")
        if not commit:
            raise SystemExit("begin runs at a commit (slurm/job.sh sets PROTOSSL_RAD_COMMIT)")
        code = code_fingerprint(REPO, commit, CODE_PATHS)
        action, path = begin(Path(rest[0]), rest[1], rest[2:], job_id, commit, code)
        print(action, path)
    elif command == "finish" and len(rest) == 1:
        record = finish(Path(rest[0]))
        print(f"finished {rest[0]}: {', '.join(record['outputs'])}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
