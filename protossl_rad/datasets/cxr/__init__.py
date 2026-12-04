from collections.abc import Mapping, Sequence
from typing import Type

from torch.utils.data import ConcatDataset

from ...defines import SPLIT_T, VIEW_T
from ._base_cxr_dataset import BaseCXRDataset
from ._brax_dataset import BraxDataset
from ._chexpert_dataset import ChexpertDataset
from ._chexpertplus_dataset import ChexpertPlusDataset
from ._cxr_image_io import read_cxr_image, to_uint8_gray
from ._image_manifest import MANIFEST_COLUMNS, read_image_manifest
from ._label_set import LabelSet, open_label_set
from ._mimic_cxr_dataset import MimicCXRDataset
from ._report_labels import CHEXBERT_LABELS, combine_sections, encode_report_labels, get_report_labels
from ._rexgradient_dataset import RexGradientDataset

DATASETS: dict[str, Type[BaseCXRDataset]] = {
    "brax": BraxDataset,
    "chexpert": ChexpertDataset,
    "chexpertplus": ChexpertPlusDataset,
    "mimic-cxr": MimicCXRDataset,
    "rexgradient": RexGradientDataset,
}
# used for self-supervised pretraining, downstream datasets must never be added here
PRETRAIN_DATASETS = ["chexpertplus", "mimic-cxr", "rexgradient"]
# downstream transfer only, never used in pretraining: their own train / val / test splits and image labels
DOWNSTREAM_DATASETS: list[str] = ["brax"]
# pretraining defaults: frontal views only, and drop images smaller than a 518px global crop (only ReXGradient has
# such images, MIMIC-CXR and CheXpert+ are all >= 695px)
PRETRAIN_VIEWS: tuple[VIEW_T, ...] = ("frontal",)
PRETRAIN_MIN_SHORT_EDGE = 518


def make_dataset(name: str, *, dataset_path: str, **kwargs) -> BaseCXRDataset:
    """
    :param name: dataset name, one of `DATASETS`
    :param dataset_path: full path to the root of the source dataset (e.g. `/path/to/mimic-cxr`)
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name}, expected one of {list(DATASETS)}")
    return DATASETS[name](dataset_path=dataset_path, **kwargs)


def make_pretrain_dataset(
    *,  # enforce kwargs
    dataset_paths: Mapping[str, str],
    split: SPLIT_T = "train",
    views: Sequence[VIEW_T] | None = PRETRAIN_VIEWS,
    min_short_edge: int | None = PRETRAIN_MIN_SHORT_EDGE,
    report_labels_paths: Mapping[str, str] | None = None,
    image_manifest: str | None = None,
    **kwargs,
) -> ConcatDataset:
    """
    :param dataset_paths: pretraining dataset name -> full path to the root of that source dataset,
        the datasets used are exactly the keys given
    :param views: canonical views to keep, `None` keeps all views (as in RAD-DINO)
    :param min_short_edge: drop images whose source short edge is smaller than this, `None` keeps all sizes
    :param report_labels_paths: pretraining dataset name -> full path to its directory of the report label export,
        for every dataset in `dataset_paths` or None. keeps only images of labelled studies and attaches the labels
        (see `_report_labels`)
    :param image_manifest: full path to an image manifest listing every dataset in `dataset_paths` (see
        `_image_manifest`; a label set's, see `open_label_set`), keeps exactly its images; give the same manifest to
        runs that must see the same images
    """
    if not dataset_paths:
        raise ValueError("dataset_paths must name at least one pretraining dataset")
    unknown = set(dataset_paths) - set(PRETRAIN_DATASETS)
    if unknown:
        raise ValueError(f"{unknown} are not pretraining datasets, expected a subset of {PRETRAIN_DATASETS}")
    # all or none, so the image set never depends on which datasets happened to get labels
    if report_labels_paths is not None and set(report_labels_paths) != set(dataset_paths):
        raise ValueError(
            f"report_labels_paths has {sorted(report_labels_paths)}, expected every dataset in {sorted(dataset_paths)}"
        )
    if image_manifest is not None:
        listed = set(read_image_manifest(image_manifest)["dataset"])
        if listed != set(dataset_paths):
            raise ValueError(f"{image_manifest} lists {sorted(listed)}, expected exactly {sorted(dataset_paths)}")
    return ConcatDataset(
        [
            make_dataset(
                name,
                dataset_path=path,
                split=split,
                views=views,
                min_short_edge=min_short_edge,
                **({} if report_labels_paths is None else {"report_labels_path": report_labels_paths[name]}),
                **({} if image_manifest is None else {"image_manifest": image_manifest}),
                **kwargs,
            )
            for name, path in dataset_paths.items()
        ]
    )
