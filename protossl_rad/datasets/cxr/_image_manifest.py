"""
An image manifest fixes a pretraining image set (as RAD-DINO's training_images.csv): one row per image, every split,
the images.csv of a label set (`_label_set`, built by `protossl_rad.tools.build_label_set`). Datasets given a
manifest keep exactly its images of their split and fail if their other filters (views, min short edge, report
labels) would drop any, so every run given the same manifest sees the same images.
"""

import functools

import pandas as pd

MANIFEST_COLUMNS = ["dataset", "image_id", "study_id", "split"]


@functools.lru_cache(maxsize=4)
def read_image_manifest(path: str) -> pd.DataFrame:
    # cached: each pretraining dataset reads the same file. callers must not modify the returned frame
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != MANIFEST_COLUMNS:
        raise ValueError(f"{path} has columns {list(df.columns)}, expected {MANIFEST_COLUMNS}")
    assert not df.duplicated(["dataset", "image_id"]).any(), f"{path} lists an image twice"
    return df
