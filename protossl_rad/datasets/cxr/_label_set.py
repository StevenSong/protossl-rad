"""
A label set is a never-modified directory, built by `protossl_rad.tools.build_label_set`, that fixes the images and
report labels of a pretraining run (see docs/label-sets.md):

    <root>/export/<export dataset>/<section>/chexbert14/{labels.csv,manifest.json}  copied report label export
    <root>/images.csv       image manifest (`_image_manifest`) derived from the copied export and the source datasets
    <root>/provenance.json  inputs, code version, rules, checksums of every other file

Runs that must see the same images open the same label set (checked by the images.csv checksum) and pass
`image_manifest`, plus `report_labels_paths` when they use the labels.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

LABEL_SET_FORMAT = "protossl-rad-label-set-v1"
IMAGES_FILE = "images.csv"
PROVENANCE_FILE = "provenance.json"
EXPORT_DIR = "export"


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read_provenance(root: str | Path) -> dict:
    with open(Path(root) / PROVENANCE_FILE) as f:
        provenance = json.load(f)
    if provenance.get("format") != LABEL_SET_FORMAT:
        raise ValueError(f"{root} is not a {LABEL_SET_FORMAT} label set (format {provenance.get('format')})")
    return provenance


@dataclass(frozen=True)
class LabelSet:
    root: str
    image_manifest: str  # full path to images.csv
    report_labels_paths: dict[str, str]  # pretraining dataset name -> full path to its copied export directory
    images_sha256: str
    provenance: dict


def open_label_set(root: str, images_sha256: str | None = None) -> LabelSet:
    """
    :param root: full path to the label set directory
    :param images_sha256: expected checksum of its images.csv (as recorded by the run's config), checked if given
    """
    provenance = read_provenance(root)
    image_manifest = str(Path(root) / IMAGES_FILE)
    actual = file_sha256(image_manifest)
    if actual != provenance["files"][IMAGES_FILE]:
        raise ValueError(f"{image_manifest} doesn't match the checksum in its provenance")
    if images_sha256 is not None and actual != images_sha256:
        raise ValueError(f"{image_manifest} has sha256 {actual}, expected {images_sha256}")
    report_labels_paths = {
        name: str(Path(root) / d["report_labels"]["export_dir"]) for name, d in provenance["datasets"].items()
    }
    return LabelSet(
        root=str(root),
        image_manifest=image_manifest,
        report_labels_paths=report_labels_paths,
        images_sha256=actual,
        provenance=provenance,
    )
