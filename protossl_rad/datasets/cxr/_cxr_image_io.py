import numpy as np
from PIL import Image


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


def read_dicom_image(path: str) -> Image.Image:
    """
    a single-frame grayscale DICOM as 8-bit grayscale, as displayed: the modality rescale, then the first linear VOI
    window (DICOM PS3.3 C.11.2.1.2.1) if the file has one, else min-max over the image, MONOCHROME1 inverted. needs
    the dicom extra (pydicom, pylibjpeg-openjpeg for JPEG 2000)
    """
    import pydicom

    ds = pydicom.dcmread(path)
    unsupported = [t for t in ("ModalityLUTSequence", "VOILUTSequence") if t in ds]
    function = str(ds.get("VOILUTFunction", "LINEAR")).upper()
    if unsupported or function != "LINEAR" or int(ds.get("SamplesPerPixel", 1)) != 1:
        raise ValueError(f"{path}: unsupported DICOM {unsupported} VOI LUT function {function}")
    x = ds.pixel_array.astype(np.float64) * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0))
    if "WindowCenter" in ds and "WindowWidth" in ds:
        first = lambda v: float(v[0] if isinstance(v, pydicom.multival.MultiValue) else v)  # noqa: E731
        center, width = first(ds.WindowCenter), first(ds.WindowWidth)
        if width < 1:
            raise ValueError(f"{path}: window width {width} < 1")
        y = np.clip((x - (center - 0.5)) / max(width - 1, 1) + 0.5, 0, 1)
    else:
        lo, hi = x.min(), x.max()
        y = (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
    if ds.PhotometricInterpretation == "MONOCHROME1":
        y = 1 - y
    elif ds.PhotometricInterpretation != "MONOCHROME2":
        raise ValueError(f"{path}: photometric interpretation {ds.PhotometricInterpretation}, expected MONOCHROME1/2")
    return Image.fromarray(np.rint(y * 255).astype(np.uint8))


# dataset name -> its source image reader, for datasets whose files read_cxr_image can't read (a module-level function,
# picklable into cache workers). a change to what a reader returns needs a CACHE_VERSION bump
IMAGE_READERS = {"vindr-cxr": read_dicom_image}


def image_reader(name: str):
    return IMAGE_READERS.get(name, read_cxr_image)
