import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
import torch

from ...defines import SPLIT_T, VIEW_T
from .._utils import validate_label_subset
from ._base_cxr_dataset import BaseCXRDataset
from ._chexpertplus_dataset import encode_chexbert
from ._report_labels import CHEXBERT_LABELS

# BRAX (Brazilian labeled chest x-ray dataset, PhysioNet): one row per image, with the study's 14 CheXpert labels
# (CheXpert labeler on the reports: 1 / 0 / -1 uncertain / blank not mentioned) and the DICOM ViewPosition. images at
#   <root>/images/id_<patient>/Study_<uid>/Series_<uid>/image-<uid>.png (8-bit, long edge 1024)
# ViewPosition is blank for ~27% of images, a mix of frontal and lateral, so they are "other" (not frontal)
METADATA_FILE = "master_spreadsheet_update.csv"
# BRAX has no official split: patients are split by a hash of their id, so the split never depends on row order or on
# which images are selected. buckets of 100: train [0, 70), val [70, 80), test [80, 100)
SPLIT_BUCKETS = {"train": 70, "val": 80, "test": 100}


def patient_split(patient_id: str) -> SPLIT_T:
    bucket = int.from_bytes(hashlib.sha256(patient_id.encode("utf-8")).digest()[:8], "big") % 100
    return next(split for split, end in SPLIT_BUCKETS.items() if bucket < end)


def get_brax_metadata(dataset_path: str) -> pd.DataFrame:
    """
    one row per image: the `BaseCXRDataset` columns and one int column per label (`encode_chexbert`). not cached: one
    small csv file
    """
    raw = pd.read_csv(Path(dataset_path) / METADATA_FILE, index_col=0, dtype={"PatientID": str, "PngPath": str})
    parts = raw["PngPath"].str.removesuffix(".png").str.split("/", expand=True)
    assert (parts[0] == "images").all() and (parts[1] == raw["PatientID"]).all()
    return pd.DataFrame(
        {
            "image_id": parts[4],
            "patient_id": raw["PatientID"],
            # an accession number can belong to two patients, the study directory can't
            "study_id": parts[2],
            "split": raw["PatientID"].map(patient_split),
            "view_raw": raw["ViewPosition"],
            "rel_path": raw["PngPath"],
            **encode_chexbert(raw),
        }
    )


class BraxDataset(BaseCXRDataset):
    name = "brax"
    metadata_files = (METADATA_FILE,)

    def __init__(
        self,
        *,  # enforce kwargs
        dataset_path: str,
        split: SPLIT_T,
        views: Sequence[VIEW_T] | None = None,
        min_short_edge: int | None = None,
        transform: Callable | None = None,
        as_rgb: bool = True,
        use_cache: bool = True,
        build_cache: bool = False,
        label_subset: Sequence[str] | None = None,
    ):
        """
        report labels (`CHEXBERT_LABELS`, the CheXpert+ label names and order: 1, 0, UNKNOWN_LABEL for uncertain, not
        mentioned = 0), always attached. min_short_edge isn't supported (no image sizes in the metadata; the frontal
        PNGs' short edges are >= 400)
        :param label_subset: optional subset of `CHEXBERT_LABELS` to keep, in this order
        """
        df = get_brax_metadata(dataset_path)
        self._setup(
            full_df=df,
            dataset_path=dataset_path,
            split=split,
            views=views,
            min_short_edge=min_short_edge,
            transform=transform,
            as_rgb=as_rgb,
            use_cache=use_cache,
            build_cache=build_cache,
        )
        self.label_names = list(label_subset) if label_subset is not None else list(CHEXBERT_LABELS)
        validate_label_subset(self.label_names, CHEXBERT_LABELS)
        self.labels = torch.tensor(self._df[self.label_names].to_numpy(copy=True), dtype=torch.long)
