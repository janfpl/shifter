"""Image helpers for the raw-data tile picker (numpy only, no Qt).

Kept separate from :mod:`shifter.tile_picker` so they can be used and tested
without a display.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from shifter.raw_scanner import MIP_VIEWS, RawChannelFile
from shifter.utils import DEFAULT_COLORMAPS

logger = logging.getLogger(__name__)

#: RGB of each napari colormap name used for channels.
COLORMAP_RGB: dict[str, tuple[float, float, float]] = {
    "magenta": (1.0, 0.0, 1.0),
    "yellow": (1.0, 1.0, 0.0),
    "cyan": (0.0, 1.0, 1.0),
    "green": (0.0, 1.0, 0.0),
    "red": (1.0, 0.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "gray": (1.0, 1.0, 1.0),
}

THUMB_MAX = 512  # cached thumbnail size (longest side, pixels)


def channel_colour(order: int) -> tuple[float, float, float]:
    """Colour of the *order*-th channel (magenta, yellow, cyan, green, ...)."""
    name = DEFAULT_COLORMAPS[order % len(DEFAULT_COLORMAPS)]
    return COLORMAP_RGB.get(name, (1.0, 1.0, 1.0))


# --------------------------------------------------------------------------- #
# Image helpers (no Qt)
# --------------------------------------------------------------------------- #

def load_mip_jpg(path: Path, max_size: int = THUMB_MAX) -> np.ndarray | None:
    """Read a MIP JPG as a float32 grayscale image in [0, 1], at most *max_size* px.

    JPEG ``draft`` mode decodes at a reduced scale, so even 2048 px MIPs of a
    20x20 grid load quickly.
    """
    from PIL import Image

    try:
        with Image.open(path) as im:
            im.draft("L", (max_size, max_size))
            im = im.convert("L")
            if max(im.size) > max_size:
                im.thumbnail((max_size, max_size))
            return np.asarray(im, dtype=np.float32) / 255.0
    except (OSError, ValueError) as exc:
        logger.debug("Could not read %s: %s", path, exc)
        return None


def orient_xy(img: np.ndarray, image_axes: tuple[int, int, int] | None) -> np.ndarray:
    """Turn a camera-oriented XY MIP into sample orientation (see raw_scanner)."""
    if image_axes is None:
        return img
    swap, flip_cols, flip_rows = image_axes
    if swap:
        img = img.T
    if flip_cols:
        img = img[:, ::-1]
    if flip_rows:
        img = img[::-1, :]
    return np.ascontiguousarray(img)


def orient_side(
    img: np.ndarray,
    depth: int | None,
    lateral: int | None,
    z_ratio: float,
) -> np.ndarray:
    """Put Z on the vertical axis of a side MIP and stretch it to true proportions.

    *depth* / *lateral* are the stack's Z and in-plane sizes in voxels, used to
    tell which image axis is Z (JPGs may be downscaled, so proportions are
    compared rather than sizes). *z_ratio* is Z step / pixel size.
    """
    h, w = img.shape
    if depth and lateral and depth != lateral:
        want = depth / lateral  # rows/cols if rows are Z
        rows_are_z = abs(h / w - want) <= abs(w / h - want)
        if not rows_are_z:
            img = img.T
    h, w = img.shape
    if z_ratio > 0 and abs(z_ratio - 1.0) > 1e-3:
        new_h = max(1, int(round(h * z_ratio)))
        idx = np.minimum((np.arange(new_h) / z_ratio).astype(int), h - 1)
        img = img[idx, :]
    # Keep the cached size bounded after stretching.
    scale = max(img.shape) / THUMB_MAX
    if scale > 1:
        r = np.minimum((np.arange(int(img.shape[0] / scale)) * scale).astype(int), img.shape[0] - 1)
        c = np.minimum((np.arange(int(img.shape[1] / scale)) * scale).astype(int), img.shape[1] - 1)
        img = img[np.ix_(r, c)]
    return np.ascontiguousarray(img)


def composite_rgb(
    images: list[np.ndarray | None],
    colours: list[tuple[float, float, float]],
    gain: float = 1.0,
) -> np.ndarray | None:
    """Additive colour composite of grayscale images -> ``uint8`` RGB.

    Images of different sizes are cropped to the smallest common shape.
    Returns None when no image is available.
    """
    present = [(im, col) for im, col in zip(images, colours) if im is not None]
    if not present:
        return None
    h = min(im.shape[0] for im, _ in present)
    w = min(im.shape[1] for im, _ in present)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for im, col in present:
        rgb += im[:h, :w, None] * np.asarray(col, dtype=np.float32)[None, None, :]
    rgb *= gain
    return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)


def thumbnail_for(rf: RawChannelFile, view: str) -> np.ndarray | None:
    """Oriented, size-bounded MIP thumbnail of one stack for *view* (XY/XZ/YZ)."""
    axis = MIP_VIEWS[view]
    img = load_mip_jpg(rf.mip_path(axis, "jpg"))
    if img is None:
        return None
    if view == "XY":
        return orient_xy(img, rf.image_axes)
    depth = lateral = None
    z_ratio = 1.0
    if rf.image_size_vx:
        w, h, depth = rf.image_size_vx
        lateral = h if view == "YZ" else w
    if rf.voxel_size_um and rf.voxel_size_um[0] > 0:
        z_ratio = rf.voxel_size_um[2] / rf.voxel_size_um[0]
    return orient_side(img, depth, lateral, z_ratio)


def stack_brightness(rf: RawChannelFile) -> float | None:
    """Mean of the stack's XY maximum projection (TIFF), as a brightness measure.

    The TIFF MIPs keep the camera intensities (the JPGs are contrast-stretched
    per image, so they cannot be compared between channels). Returns None when
    the TIFF is missing or unreadable.
    """
    import tifffile

    path = rf.mip_path("z", "tiff")
    if not path.is_file():
        return None
    try:
        return float(np.asarray(tifffile.imread(path), dtype=np.float64).mean())
    except Exception:  # noqa: BLE001 - brightness is only a default choice
        logger.debug("Could not read %s", path, exc_info=True)
        return None
