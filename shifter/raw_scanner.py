"""Index a Luxendo raw acquisition (experiment folder) by tile, channel and timepoint.

A raw experiment folder looks like this::

    <experiment>/
        raw/
            stack_4-x00-y01_channel_0-561_obj_right/
                Cam_right_00000.lux.h5      <- raw stack, timepoint 0
                Cam_right_00000.json        <- acquisition metadata
                Cam_right_00001.lux.h5      <- timepoint 1 (time series)
                mip/Cam_right_00000.max.{x,y,z}.{jpg,tiff}
            stack_4-x00-y02_channel_0-561_obj_right/
            ...
        processed/
        landmarks.lmvx.json                 <- written here

Single-tile acquisitions use a plain stack name (``stack_1_channel_0-488_obj_right``).

Everything here only reads: it never writes inside the experiment folder.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_STACK_DIR_RE = re.compile(
    r"^stack_(?P<stack>.+?)_channel_(?P<channel>\d+)(?:-(?P<desc>[^_]*))?_obj_(?P<obj>.+)$",
    re.IGNORECASE,
)
_CAM_FILE_RE = re.compile(r"^Cam_(?P<cam>.+)_(?P<tp>\d+)\.lux\.h5$", re.IGNORECASE)
_GRID_RE = re.compile(r"x(?P<x>\d+)-y(?P<y>\d+)", re.IGNORECASE)

#: Projection axis of each MIP file -> the view it shows.
MIP_VIEWS = {"XY": "z", "XZ": "y", "YZ": "x"}


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #

@dataclass
class RawChannelFile:
    """One raw stack: a single tile, channel and timepoint."""

    path: Path
    json_path: Path | None
    stack: str
    channel: str
    objective: str
    camera: str
    time_point: int
    folder_description: str = ""

    # Filled from the metadata JSON (if present and readable).
    wavelength: str = ""
    wavelength_source: str = ""
    voxel_size_um: tuple[float, float, float] | None = None  # (x, y, z)
    image_size_vx: tuple[int, int, int] | None = None  # (x, y, z)
    position_um: tuple[float, float] | None = None  # tile centre, sample space
    image_axes: tuple[int, int, int] | None = None  # see _image_axes()

    def mip_path(self, axis: str, ext: str = "jpg") -> Path:
        """Path of the Luxendo MIP along *axis* ('x', 'y' or 'z')."""
        stem = self.path.name[: -len(".lux.h5")]
        return self.path.parent / "mip" / f"{stem}.max.{axis}.{ext}"

    @property
    def label(self) -> str:
        """Short channel label such as ``ch0 561``."""
        return f"ch{self.channel} {self.wavelength}".strip()


@dataclass
class RawTile:
    """All channels and timepoints of one stack (tile) position."""

    stack: str
    objective: str
    camera: str
    files: dict[tuple[str, int], RawChannelFile] = field(default_factory=dict)

    @property
    def grid_xy(self) -> tuple[int, int] | None:
        m = _GRID_RE.search(self.stack)
        return (int(m["x"]), int(m["y"])) if m else None

    @property
    def position_um(self) -> tuple[float, float] | None:
        for f in self.files.values():
            if f.position_um is not None:
                return f.position_um
        return None

    @property
    def name(self) -> str:
        return self.stack

    def channel_files(self, time_point: int) -> list[RawChannelFile]:
        """This tile's files at *time_point*, ordered by channel index."""
        out = [f for (ch, tp), f in self.files.items() if tp == time_point]
        return sorted(out, key=lambda f: _natural_key(f.channel))


@dataclass
class RawExperiment:
    """A scanned raw experiment folder."""

    root: Path  # experiment folder (holds raw/ and processed/)
    raw_dir: Path
    tiles: list[RawTile]
    warnings: list[str] = field(default_factory=list)

    @property
    def channels(self) -> list[str]:
        chans = {f.channel for t in self.tiles for f in t.files.values()}
        return sorted(chans, key=_natural_key)

    @property
    def time_points(self) -> list[int]:
        return sorted({f.time_point for t in self.tiles for f in t.files.values()})

    def wavelength(self, channel: str) -> str:
        """Wavelength of *channel* (first one found across tiles), or ''."""
        for t in self.tiles:
            for f in t.files.values():
                if f.channel == channel and f.wavelength:
                    return f.wavelength
        return ""

    def tile(self, stack: str) -> RawTile:
        for t in self.tiles:
            if t.stack == stack:
                return t
        raise KeyError(stack)

    def summary(self) -> str:
        chans = ", ".join(
            f"{c}" + (f" ({self.wavelength(c)})" if self.wavelength(c) else "")
            for c in self.channels
        )
        tps = self.time_points
        objs = sorted({t.objective for t in self.tiles})
        cams = sorted({t.camera for t in self.tiles})
        cols, rows = grid_shape(self.tiles)
        grid = f"{cols}×{rows} grid, " if len(self.tiles) > 1 else ""
        return (
            f"{len(self.tiles)} tile(s) ({grid}{len(self.tiles)} present) · "
            f"channels {chans} · {len(tps)} timepoint(s) · "
            f"obj {'/'.join(objs)} · cam {'/'.join(cams)}"
        )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _natural_key(text: str) -> list[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(text))]


def find_raw_dir(folder: Path | str) -> tuple[Path, Path] | None:
    """Return ``(experiment_root, raw_dir)`` if *folder* is a raw experiment.

    Accepts the experiment folder itself or its ``raw`` subfolder.
    """
    folder = Path(folder)
    candidates = [(folder, folder / "raw")]
    if folder.name.lower() == "raw":
        candidates.append((folder.parent, folder))
    for root, raw in candidates:
        if raw.is_dir() and any(
            d.is_dir() and _STACK_DIR_RE.match(d.name) for d in raw.iterdir()
        ):
            return root, raw
    return None


def is_raw_experiment(folder: Path | str) -> bool:
    try:
        return find_raw_dir(folder) is not None
    except OSError:
        return False


def wavelength_from_metadata(meta: dict[str, Any], folder_desc: str = "") -> tuple[str, str]:
    """Wavelength of a raw stack as ``(value, source)``.

    Uses the laser that was switched on. Falls back to the channel description,
    then to the description in the folder name. Returns ``("", "")`` if none of
    these gives an answer.
    """
    lasers = (meta.get("metaData") or {}).get("lasers") or []
    on = []
    for laser in lasers:
        if isinstance(laser, dict) and laser.get("on") in (True, "true", "True", 1):
            wl = laser.get("wavelength_nm")
            if wl not in (None, "", 0):
                try:
                    on.append(str(int(round(float(wl)))))
                except (TypeError, ValueError):
                    on.append(str(wl))
    if len(on) == 1:
        return on[0], "laser state"

    proc = meta.get("processingInformation") or {}
    desc = str(proc.get("channel_description") or "").strip()
    if desc:
        return desc, "channel description"
    if folder_desc:
        return folder_desc, "folder name"
    if len(on) > 1:
        return "/".join(on), "laser state (several lasers on)"
    return "", ""


def _compose_affines(affines: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Compose Luxendo ``affine_to_sample`` steps (applied in list order)."""
    m = np.eye(3)
    t = np.zeros(3)
    for step in affines:
        a = np.asarray(step.get("matrix", np.eye(3)), dtype=float).reshape(3, 3)
        b = np.asarray(step.get("translation", [0, 0, 0]), dtype=float).reshape(3)
        m = a @ m
        t = a @ t + b
    return m, t


def _image_axes(m: np.ndarray) -> tuple[int, int, int]:
    """How the image X/Y axes map onto sample X/Y.

    Returns ``(swap, flip_cols, flip_rows)`` describing how to turn the
    camera image into a sample-oriented thumbnail: transpose when the image
    X axis runs along sample Y, then flip columns / rows when the axis points
    the negative way.
    """
    ax = m[:2, 0]  # image X in sample XY
    ay = m[:2, 1]  # image Y in sample XY
    if abs(ax[0]) >= abs(ax[1]):
        return 0, int(ax[0] < 0), int(ay[1] < 0)
    # Image X runs along sample Y: after a transpose, rows follow image X.
    return 1, int(ay[0] < 0), int(ax[1] < 0)


def _read_metadata(rf: RawChannelFile) -> None:
    if rf.json_path is None or not rf.json_path.is_file():
        rf.wavelength, rf.wavelength_source = (
            (rf.folder_description, "folder name") if rf.folder_description else ("", "")
        )
        return
    try:
        meta = json.loads(rf.json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Could not read %s: %s", rf.json_path, exc)
        rf.wavelength, rf.wavelength_source = (
            (rf.folder_description, "folder name") if rf.folder_description else ("", "")
        )
        return

    rf.wavelength, rf.wavelength_source = wavelength_from_metadata(meta, rf.folder_description)
    proc = meta.get("processingInformation") or {}

    # The metadata is the authority for the stack name used in landmarks.
    stack = proc.get("stack")
    if isinstance(stack, str) and stack:
        rf.stack = stack

    vox = proc.get("voxel_size_um") or {}
    try:
        rf.voxel_size_um = (float(vox["width"]), float(vox["height"]), float(vox["depth"]))
    except (KeyError, TypeError, ValueError):
        pass
    size = proc.get("image_size_vx") or {}
    try:
        rf.image_size_vx = (int(size["width"]), int(size["height"]), int(size["depth"]))
    except (KeyError, TypeError, ValueError):
        pass

    affines = proc.get("affine_to_sample")
    if isinstance(affines, list) and affines:
        try:
            m, t = _compose_affines(affines)
            if rf.image_size_vx is not None:
                w, h, d = rf.image_size_vx
                centre = np.array([(w - 1) / 2, (h - 1) / 2, (d - 1) / 2])
            else:
                centre = np.zeros(3)
            p = m @ centre + t
            if all(math.isfinite(v) for v in p[:2]):
                rf.position_um = (float(p[0]), float(p[1]))
            rf.image_axes = _image_axes(m)
        except (TypeError, ValueError) as exc:
            logger.debug("Bad affine in %s: %s", rf.json_path, exc)


# --------------------------------------------------------------------------- #
# Scanning
# --------------------------------------------------------------------------- #

def scan_raw_experiment(folder: Path | str, read_metadata: bool = True) -> RawExperiment:
    """Scan a raw experiment folder.

    Metadata JSONs are read once per tile and channel (for the first timepoint
    found); later timepoints reuse them, as the acquisition settings do not
    change within a time series.
    """
    found = find_raw_dir(folder)
    if found is None:
        raise ValueError(
            f"{folder} is not a Luxendo raw experiment folder "
            "(expected a 'raw' folder containing stack_..._channel_..._obj_... folders)."
        )
    root, raw_dir = found
    tiles: dict[tuple[str, str, str], RawTile] = {}
    warnings: list[str] = []

    for d in sorted(raw_dir.iterdir(), key=lambda p: _natural_key(p.name)):
        if not d.is_dir():
            continue
        m = _STACK_DIR_RE.match(d.name)
        if not m:
            continue
        stack_from_name = m["stack"]
        ch = m["channel"]
        desc = m["desc"] or ""
        obj = m["obj"]
        meta_cache: RawChannelFile | None = None
        cams = []
        for f in sorted(d.iterdir(), key=lambda p: _natural_key(p.name)):
            fm = _CAM_FILE_RE.match(f.name)
            if not fm or not f.is_file():
                continue
            cam = fm["cam"]
            tp = int(fm["tp"])
            js = f.with_name(f.name[: -len(".lux.h5")] + ".json")
            rf = RawChannelFile(
                path=f,
                json_path=js if js.is_file() else None,
                stack=stack_from_name,
                channel=ch,
                objective=obj,
                camera=cam,
                time_point=tp,
                folder_description=desc,
            )
            if read_metadata:
                if meta_cache is None or meta_cache.camera != cam:
                    _read_metadata(rf)
                    meta_cache = rf
                else:
                    for attr in (
                        "stack", "wavelength", "wavelength_source", "voxel_size_um",
                        "image_size_vx", "position_um", "image_axes",
                    ):
                        setattr(rf, attr, getattr(meta_cache, attr))
            else:
                rf.wavelength = desc
                rf.wavelength_source = "folder name" if desc else ""
            cams.append(cam)
            key = (rf.stack, obj, cam)
            tile = tiles.setdefault(key, RawTile(stack=rf.stack, objective=obj, camera=cam))
            if (ch, tp) in tile.files:
                warnings.append(f"Duplicate stack for {rf.stack} ch{ch} tp{tp}: {f}")
            tile.files[(ch, tp)] = rf
        if not cams:
            warnings.append(f"No Cam_*.lux.h5 files in {d.name}")

    tile_list = sorted(tiles.values(), key=lambda t: _natural_key(t.stack))
    if not tile_list:
        raise ValueError(f"No raw stacks found in {raw_dir}")
    views = {(t.objective, t.camera) for t in tile_list}
    if len(views) > 1:
        warnings.append(
            "More than one objective/camera view found: "
            + ", ".join(f"obj {o} / cam {c}" for o, c in sorted(views))
        )
    for t in tile_list:
        for f in t.files.values():
            if not f.wavelength:
                warnings.append(f"No wavelength found for {t.stack} ch{f.channel}")
                break
    return RawExperiment(root=root, raw_dir=raw_dir, tiles=tile_list, warnings=warnings)


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #

def _cluster(values: list[float], tol: float) -> list[float]:
    """Sorted cluster centres of 1-D *values* (gap > *tol* starts a new one)."""
    out: list[list[float]] = []
    for v in sorted(values):
        if out and v - out[-1][-1] <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return [sum(c) / len(c) for c in out]


def tile_layout(tiles: list[RawTile], mode: str = "stage") -> dict[str, tuple[int, int]]:
    """Grid cell ``(column, row)`` of each tile, keyed by stack name.

    ``mode="stage"`` places tiles by their sample-space position from the
    metadata (the orientation Luxendo's fused output uses), so tiles sit where
    they appear in the fused volume. ``mode="grid"`` uses the ``xNN-yNN``
    indices from the stack name (x to the right, y down). Tiles without the
    needed information fall back to the other mode, then to a single row.
    """
    if mode == "stage" and tiles and all(t.position_um is not None for t in tiles):
        xs = [t.position_um[0] for t in tiles]
        ys = [t.position_um[1] for t in tiles]
        tol = _position_tolerance(tiles)
        cx, cy = _cluster(xs, tol), _cluster(ys, tol)
        out = {}
        for t in tiles:
            x, y = t.position_um
            col = min(range(len(cx)), key=lambda i: abs(cx[i] - x))
            row = min(range(len(cy)), key=lambda i: abs(cy[i] - y))
            out[t.stack] = (col, row)
        if len(set(out.values())) == len(tiles):
            return out
    if tiles and all(t.grid_xy is not None for t in tiles):
        out = {t.stack: t.grid_xy for t in tiles}
        if len(set(out.values())) == len(tiles):
            min_x = min(c for c, _ in out.values())
            min_y = min(r for _, r in out.values())
            return {k: (c - min_x, r - min_y) for k, (c, r) in out.items()}
    return {t.stack: (i, 0) for i, t in enumerate(tiles)}


def _position_tolerance(tiles: list[RawTile]) -> float:
    """Half a tile width in µm (positions closer than this are the same column/row)."""
    for t in tiles:
        for f in t.files.values():
            if f.voxel_size_um and f.image_size_vx:
                return 0.5 * min(
                    f.voxel_size_um[0] * f.image_size_vx[0],
                    f.voxel_size_um[1] * f.image_size_vx[1],
                )
    return 1.0


def grid_shape(tiles: list[RawTile], mode: str = "stage") -> tuple[int, int]:
    layout = tile_layout(tiles, mode)
    if not layout:
        return 0, 0
    return (
        max(c for c, _ in layout.values()) + 1,
        max(r for _, r in layout.values()) + 1,
    )


def centre_tile(tiles: list[RawTile]) -> RawTile:
    """The tile closest to the centre of all tile positions.

    Uses sample-space positions when every tile has one, otherwise the grid
    indices. Ties go to the first tile in natural stack-name order, so the
    choice is repeatable.
    """
    if not tiles:
        raise ValueError("No tiles")
    if all(t.position_um is not None for t in tiles):
        pts = {t.stack: t.position_um for t in tiles}
    else:
        layout = tile_layout(tiles, mode="grid")
        pts = {k: (float(c), float(r)) for k, (c, r) in layout.items()}
    cx = sum(p[0] for p in pts.values()) / len(pts)
    cy = sum(p[1] for p in pts.values()) / len(pts)
    ordered = sorted(tiles, key=lambda t: _natural_key(t.stack))

    def dist(t: RawTile) -> float:
        x, y = pts[t.stack]
        return round(math.hypot(x - cx, y - cy), 6)

    return min(ordered, key=dist)
