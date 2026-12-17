import hashlib
import os
from pathlib import Path
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from multiprocessing.pool import ThreadPool

import pandas as pd
from PIL import Image
from tqdm import tqdm

from ..defines import CACHE_DIR, METADATA_VERSION


_metadata_build_allowed = True


@contextmanager
def metadata_build_disabled() -> Iterator[None]:
    # within this, a metadata cache miss raises instead of rebuilding (for checking a cache, e.g. a read-only copy)
    global _metadata_build_allowed
    prev, _metadata_build_allowed = _metadata_build_allowed, False
    try:
        yield
    finally:
        _metadata_build_allowed = prev


def load_cached_metadata(
    *,  # enforce kwargs
    name: str,
    build_fn: Callable[[], pd.DataFrame],
    source_files: Sequence[str] = (),
    content_key: str | None = None,
) -> pd.DataFrame:
    """
    parsing some source metadata is slow (e.g. large json), so cache the parsed table
    :param source_files: key the cache on these files' path/size/mtime so updated sources rebuild it
    :param content_key: key the cache on this instead (e.g. the sources' checksums), so one cached table serves copies
        of the sources at different paths
    """
    if content_key is not None:
        fingerprint = content_key
        changed = f"the content key {content_key} differs from when the cache was built"
    else:
        fingerprint = "_".join(f"{f}:{os.path.getsize(f)}:{os.path.getmtime(f)}" for f in source_files)
        changed = (
            f"the source files {list(source_files)} have a different path, size or mtime than when the cache was built"
        )
    hashed = hashlib.md5(f"{name}_{METADATA_VERSION}_{fingerprint}".encode("utf-8")).hexdigest()[:8]
    cache_file = os.path.join(CACHE_DIR, name, f"metadata_{hashed}.csv")
    if not os.path.exists(cache_file):
        if not _metadata_build_allowed:
            raise FileNotFoundError(f"{name} metadata is not cached as {cache_file}: {changed}")
        print(f"Building {name} metadata, caching to {cache_file}")
        df = build_fn()
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        tmp = f"{cache_file}.{os.getpid()}.tmp"
        df.to_csv(tmp, index=False)
        os.replace(tmp, cache_file)
    # always read back from disk so a fresh build and a cache hit give identical frames
    return pd.read_csv(cache_file, dtype=str, keep_default_na=False)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_image_size(path: str) -> tuple[int, int]:
    # PIL only parses the header on open, the pixel data isn't decoded
    with Image.open(path) as im:
        return im.size


def read_image_sizes(
    paths: Sequence[str],
    desc: str = "Reading image sizes",
    num_threads: int = 64,
) -> tuple[list[int], list[int]]:
    # (widths, heights) of the given image files, header reads are I/O bound so threads are enough. PIL's decompression
    # bomb check is off meanwhile: nothing is decoded, and an oversized file (e.g. BRAX's 1024 x 237,894 strips) must be
    # measured to be filtered out
    limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None
    try:
        with ThreadPool(num_threads) as pool:
            sizes = pool.imap(_read_image_size, paths, chunksize=64)
            sizes = list(tqdm(sizes, total=len(paths), desc=desc))
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    widths, heights = zip(*sizes) if sizes else ((), ())
    return list(widths), list(heights)


def validate_label_subset(label_subset: list[str], labels: list[str]):
    _labels = set(labels)
    for label in label_subset:
        if label not in _labels:
            raise ValueError(f"'{label}' is not in the current label set")
