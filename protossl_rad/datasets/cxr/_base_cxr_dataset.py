from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ...defines import SPLIT_T, UNKNOWN_LABEL, VIEW_T, canonical_view
from .._image_cache import CachedImages, SourceReader, load_cached_images
from ._cxr_image_io import read_cxr_image
from ._image_manifest import read_image_manifest
from ._report_labels import CHEXBERT_LABELS, encode_report_labels, get_report_labels

# columns every dataset's per-image metadata must have before calling `_setup`
REQUIRED_COLUMNS = ["image_id", "patient_id", "study_id", "split", "view_raw", "rel_path"]
# optional source image size columns (pixels, before cache downsampling), needed to filter by `min_short_edge`
SIZE_COLUMNS = ["width", "height"]


def with_ids(df: pd.DataFrame) -> pd.DataFrame:
    # every image of a dataset (all splits and views, so the ids don't depend on the selection), sorted by image_id:
    # sample_id = its position, source_id = its patient's position among the sorted patient ids
    df = df.sort_values("image_id").reset_index(drop=True)
    df["sample_id"] = np.arange(len(df))
    df["source_id"] = pd.factorize(df["patient_id"], sort=True)[0]
    return df


class BaseCXRDataset(Dataset, ABC):
    name: str  # cache subdirectory
    report_labels_dataset: str | None = None  # the report label export's name for this dataset, if it has labels
    # source tables the per-image metadata is parsed from, relative to the dataset root (hashed into label set
    # provenance). image sizes read from image headers aren't covered
    metadata_files: tuple[str, ...] = ()
    source_ids: torch.Tensor  # (N,), patient, N = n_images
    sample_ids: torch.Tensor  # (N,), image
    images: CachedImages  # N 8-bit grayscale images
    labels: torch.Tensor | None  # (N, C), C = n_labels
    label_names: list[str] | None  # (C,)
    _df: pd.DataFrame  # (N, ...) per-image metadata, row-aligned with the above

    @abstractmethod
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
    ):
        """
        :param dataset_path: path to the source dataset directory
        :param split: one of `"train"`, `"val"`, or `"test"`
        :param views: optional subset of canonical views (`"frontal"`, `"lateral"`, `"other"`) to keep
        :param min_short_edge: optionally drop images whose source short edge is smaller than this many pixels
        :param transform: optional transform applied to the PIL image
        :param as_rgb: replicate the grayscale image to 3 channels before `transform`
        :param use_cache: read preprocessed images from the cache, otherwise read from source on the fly
        :param build_cache: build any missing cache entries, otherwise raise if the cache is incomplete
        """
        pass

    def _setup(
        self,
        *,  # enforce kwargs
        full_df: pd.DataFrame,
        dataset_path: str,
        split: SPLIT_T,
        views: Sequence[VIEW_T] | None,
        min_short_edge: int | None,
        transform: Callable | None,
        as_rgb: bool,
        use_cache: bool,
        build_cache: bool,
        report_labels_path: str | None = None,
        image_manifest: str | None = None,
        image_ids: Collection[str] | None = None,
        reader: SourceReader = read_cxr_image,
    ):
        # report_labels_path: full path to the dataset's directory of the report label export (see `_report_labels`),
        # keeps only images of studies with a labelled section and attaches their binary CheXbert labels. sets
        # labels / label_names (None without report labels), subclasses with their own labels set them after this.
        # image_manifest: full path to an image manifest (see `_image_manifest`), keeps exactly its images of the split
        # image_ids: also keep only these images (e.g. a training subset), ids stay those of full_df
        # full_df covers every split, so ids are stable no matter which split/views are selected
        missing_cols = set(REQUIRED_COLUMNS) - set(full_df.columns)
        assert not missing_cols, f"metadata is missing columns: {missing_cols}"
        assert set(full_df["split"]) <= {"train", "val", "test"}, set(full_df["split"])
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        if not full_df["image_id"].is_unique:
            raise ValueError(f"image_id is not unique in {self.name} metadata")

        full_df = with_ids(full_df)
        full_df["view"] = full_df["view_raw"].map(canonical_view)
        has_size = set(SIZE_COLUMNS) <= set(full_df.columns)
        if has_size:
            full_df[SIZE_COLUMNS] = full_df[SIZE_COLUMNS].astype(int)

        mask = full_df["split"] == split
        if views is not None:
            mask &= full_df["view"].isin(views)
        if min_short_edge is not None:
            if not has_size:
                raise ValueError(f"{self.name} metadata has no image sizes, can't filter by min_short_edge")
            mask &= full_df[SIZE_COLUMNS].min(axis=1) >= min_short_edge
        report_labels = None
        if report_labels_path is not None:
            if self.report_labels_dataset is None:
                raise ValueError(f"{self.name} has no report labels")
            report_labels = get_report_labels(
                report_labels_path, dataset=self.report_labels_dataset, cache_name=self.name
            )
            # every labelled study has images, a miss means the label export and the metadata disagree on study ids
            unknown = report_labels.index[~report_labels.index.isin(full_df["study_id"])]
            assert unknown.empty, f"{len(unknown)} labelled studies not in {self.name} metadata: {list(unknown[:5])}"
            # studies without a labelled section (no findings or impression) are dropped
            mask &= full_df["study_id"].isin(report_labels.index)
        if image_manifest is not None:
            listed = read_image_manifest(image_manifest)
            listed = listed[listed["dataset"] == self.name]
            if listed.empty:
                raise ValueError(f"{image_manifest} lists no {self.name} images")
            meta = full_df.set_index("image_id").reindex(listed["image_id"])[["study_id", "split"]]
            unknown = listed["image_id"][meta["split"].isna().to_numpy()]
            assert unknown.empty, f"{len(unknown)} manifest images not in {self.name} metadata: {list(unknown[:5])}"
            assert (meta.to_numpy() == listed[["study_id", "split"]].to_numpy()).all(), (
                f"{image_manifest} disagrees with the {self.name} metadata on some images' study or split"
            )
            listed = set(listed.loc[listed["split"] == split, "image_id"])
            mask &= full_df["image_id"].isin(listed)
        if image_ids is not None:
            mask &= full_df["image_id"].isin(image_ids)
        df = full_df[mask].reset_index(drop=True)
        if image_manifest is not None and len(df) != len(listed):
            dropped = sorted(listed - set(df["image_id"]))
            raise ValueError(
                f"{len(dropped)} {self.name} {split} images of {image_manifest} are excluded by the views, "
                f"min_short_edge or report label filters, e.g. {dropped[:5]}"
            )
        self.labels = None
        self.label_names = None
        if report_labels is not None:
            self.label_names = list(CHEXBERT_LABELS)
            labels = encode_report_labels(report_labels).loc[df["study_id"]]
            self.labels = torch.tensor(labels.to_numpy(), dtype=torch.long)
        self._load(
            df=df,
            dataset_path=dataset_path,
            split=split,
            transform=transform,
            as_rgb=as_rgb,
            use_cache=use_cache,
            build_cache=build_cache,
            reader=reader,
        )

    def _load(
        self,
        *,  # enforce kwargs
        df: pd.DataFrame,
        dataset_path: str,
        split: SPLIT_T,
        transform: Callable | None,
        as_rgb: bool,
        use_cache: bool,
        build_cache: bool,
        reader: SourceReader = read_cxr_image,
    ):
        # the selected images (rows with sample_id and source_id, see `with_ids`), from a source dataset's metadata
        # (`_setup`) or a data manifest (`ManifestCXRDataset`)
        self._df = df
        self.source_ids = torch.tensor(df["source_id"].to_numpy())
        self.sample_ids = torch.tensor(df["sample_id"].to_numpy())
        self.transform = transform
        self.as_rgb = as_rgb
        self.images = load_cached_images(
            name=self.name,
            dataset_path=dataset_path,
            split=split,
            rel_paths=list(df["rel_path"]),
            reader=reader,
            use_cache=use_cache,
            build_cache=build_cache,
        )
        assert self.source_ids.shape[0] == len(self.images)
        assert self.source_ids.shape[0] == self.sample_ids.shape[0]

    def __getitem__(self, i: int) -> dict:
        image = self.images[i]
        if self.as_rgb:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        ret = {
            "image": image,
            "source_id": self.source_ids[i],  # (,)
            "sample_id": self.sample_ids[i],  # (,)
        }
        if self.labels is not None:
            ret["label"] = self.labels[i]  # (C,)
        return ret

    def __len__(self) -> int:
        return len(self.images)

    def get_label_weights(self) -> torch.Tensor:
        if self.labels is None:
            raise ValueError("This dataset does not have any labels!")
        # labels should always be one-hot encoded, unknown labels don't count
        n_known = (self.labels != UNKNOWN_LABEL).sum(dim=0)
        per_label_count = (self.labels == 1).sum(dim=0)
        return (n_known - per_label_count) / per_label_count
