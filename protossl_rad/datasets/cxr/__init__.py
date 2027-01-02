from typing import Type

from ...defines import VIEW_T
from ._base_cxr_dataset import BaseCXRDataset
from ._chexpert_dataset import ChexpertDataset
from ._chexpertplus_dataset import ChexpertPlusDataset
from ._cxr_image_io import read_cxr_image, to_uint8_gray
from ._data_manifest import (
    DATA_COLUMNS,
    DOWNSTREAM_DATASETS,
    PRETRAIN_DATASETS,
    DataManifest,
    ManifestCXRDataset,
    make_manifest_dataset,
    open_data_manifest,
)
from ._mimic_cxr_dataset import MimicCXRDataset
from ._report_labels import CHEXBERT_LABELS, build_report_labels, combine_sections
from ._rexgradient_dataset import RexGradientDataset

# source datasets read from their own metadata: what data manifest recipes select from
# (protossl_rad.tools.build_data_manifest) and what the cache and probe tools read. runs read data manifests
# (`open_data_manifest`, `make_manifest_dataset`); the downstream datasets (BRAX, ChestX-ray14, VinDr-CXR, PadChest,
# CheXchoNet, MIDRC SCCM VIRUS, COVID-19-NY-SBU) are read by their recipes only (`_brax_dataset`,
# `_chestxray14_dataset`, `_vindr_dataset`, `_padchest_dataset`, `_chexchonet_dataset`, `_midrc_dataset`,
# `_nysbu_dataset`)
DATASETS: dict[str, Type[BaseCXRDataset]] = {
    "chexpert": ChexpertDataset,
    "chexpertplus": ChexpertPlusDataset,
    "mimic-cxr": MimicCXRDataset,
    "rexgradient": RexGradientDataset,
}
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
