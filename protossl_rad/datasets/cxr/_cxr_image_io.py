from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from ._midrc_image_lists import INVERTED_IMAGES

_RESCALE = (("RescaleSlope", 1), ("RescaleIntercept", 0))


def to_uint8_gray(im: Image.Image) -> Image.Image:
    if im.mode in ("I;16", "I;16L", "I;16B", "I"):
        # 16-bit sources we've seen (e.g. ReXGradient) are already display-windowed over the
        # full 16-bit range, so scale linearly rather than re-windowing per image
        a = np.asarray(im, dtype=np.float32)
        a = np.clip(np.rint(a / 257.0), 0, 255).astype(np.uint8)
        return Image.fromarray(a)
    if im.mode != "L":
        return im.convert("L")
    return im


def read_cxr_image(path: str) -> Image.Image:
    # reads an 8/16-bit grayscale (or RGB) image file as 8-bit grayscale, the mode CXRs are cached in
    with Image.open(path) as im:
        im.load()
    return to_uint8_gray(im)


def _render_dicom(path: str, voi_luts: bool = False) -> Image.Image:
    # see `read_dicom_image`. voi_luts: accept files with a VOI LUT, used when they have no window
    import pydicom

    ds = pydicom.dcmread(path)
    unsupported = [t for t in ("ModalityLUTSequence", "VOILUTSequence") if t in ds]
    if voi_luts:
        unsupported = [t for t in unsupported if t != "VOILUTSequence"]
    function = str(ds.get("VOILUTFunction", "LINEAR")).upper()
    if unsupported or function != "LINEAR" or int(ds.get("SamplesPerPixel", 1)) != 1:
        raise ValueError(f"{path}: unsupported DICOM {unsupported} VOI LUT function {function}")
    # slope and intercept can be present but blank
    slope, intercept = (float(default if ds.get(t) is None else ds.get(t)) for t, default in _RESCALE)
    x = ds.pixel_array.astype(np.float64) * slope + intercept
    if ds.get("WindowCenter") is not None and ds.get("WindowWidth") is not None:
        first = lambda v: float(v[0] if isinstance(v, pydicom.multival.MultiValue) else v)  # noqa: E731
        center, width = first(ds.WindowCenter), first(ds.WindowWidth)
        if width < 1:
            raise ValueError(f"{path}: window width {width} < 1")
        y = np.clip((x - (center - 0.5)) / max(width - 1, 1) + 0.5, 0, 1)
    else:
        if "VOILUTSequence" in ds:
            from pydicom.pixels import apply_voi_lut

            x = apply_voi_lut(np.rint(x).astype(np.int64), ds, index=0, prefer_lut=True).astype(np.float64)
        lo, hi = x.min(), x.max()
        y = (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
    if ds.PhotometricInterpretation == "MONOCHROME1":
        y = 1 - y
    elif ds.PhotometricInterpretation != "MONOCHROME2":
        raise ValueError(f"{path}: photometric interpretation {ds.PhotometricInterpretation}, expected MONOCHROME1/2")
    return Image.fromarray(np.rint(y * 255).astype(np.uint8))


def read_dicom_image(path: str) -> Image.Image:
    """
    a single-frame grayscale DICOM as 8-bit grayscale, as displayed: the modality rescale, then the first linear VOI
    window (DICOM PS3.3 C.11.2.1.2.1) if the file has one, else min-max over the image, MONOCHROME1 inverted. needs
    the dicom extra (pydicom, pylibjpeg-openjpeg for JPEG 2000)
    """
    return _render_dicom(path)


def read_midrc_image(path: str) -> Image.Image:
    """
    a MIDRC SCCM VIRUS DICOM as `read_dicom_image`, except that a file with a VOI LUT is read by its window too (by the
    LUT, then min-max, if it has none), and INVERTED_IMAGES, which their headers show inverted, are inverted back. needs
    the dicom extra (pylibjpeg-libjpeg for JPEG Lossless)
    """
    im = _render_dicom(path, voi_luts=True)
    return ImageOps.invert(im) if Path(path).stem in INVERTED_IMAGES else im


# dataset name -> its source image reader, for datasets whose files read_cxr_image can't read (a module-level function,
# picklable into cache workers). a change to what a reader returns needs a CACHE_VERSION bump
IMAGE_READERS = {
    "vindr-cxr": read_dicom_image,
    "midrc-sccm-virus": read_midrc_image,
    "covid-19-ny-sbu": read_dicom_image,
}


def image_reader(name: str):
    return IMAGE_READERS.get(name, read_cxr_image)
