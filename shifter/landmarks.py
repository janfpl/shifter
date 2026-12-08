"""Turn per-channel voxel shifts into a Luxendo ``landmarks.lmvx.json``.

The Luxendo Image Processor's *Landmarks registration* aligns views by
matching landmarks with the same label. With three or fewer landmark pairs it
aligns by pure 3D translation, which is exactly a chromatic shift.

Shifter writes one landmark per channel, all on the annotated tile:

* the reference channel's point sits at the centre voxel of the stack;
* every other channel's point is the centre minus that channel's shift.

Why minus: Shifter's shift moves a channel's content to a higher index
(``corrected[z + s] = data[z]``), so a feature at ``z`` in the reference sits
at ``z - s`` in the moving channel. This was checked against hand-placed
landmarks on real data (488 / 642 vs 561: Shifter ``+44`` / ``-33``, landmarks
``-44`` / ``+34``).

Landmark coordinates are raw-stack voxel indices in ``[x, y, z]`` order, as
LuxViewer writes them. Whole voxels only.

With *lock_xy* the X and Y coordinates of every channel are written exactly
equal to the reference's, so the Image Processor cannot add a lateral shift.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

LANDMARKS_FILENAME = "landmarks.lmvx.json"
LANDMARK_LABEL = "LM_01"
LOG_FILENAME = "shifter_landmarks_log.json"


@dataclass
class LandmarkChannel:
    """One channel of the annotated tile and its shift relative to the reference."""

    stack: str
    objective: str
    camera: str
    channel: str
    time_point: int
    wavelength: str
    shift_xyz: tuple[int, int, int] = (0, 0, 0)
    is_reference: bool = False


def centre_voxel(shape_zyx: tuple[int, int, int]) -> tuple[int, int, int]:
    """Whole-voxel centre of a ``(Z, Y, X)`` stack, returned as ``(x, y, z)``."""
    nz, ny, nx = (int(v) for v in shape_zyx)
    return nx // 2, ny // 2, nz // 2


def landmark_position(
    centre_xyz: tuple[int, int, int],
    shift_xyz: tuple[int, int, int],
    lock_xy: bool = True,
) -> tuple[int, int, int]:
    """Landmark ``(x, y, z)`` of a channel with Shifter shift *shift_xyz*."""
    cx, cy, cz = (int(v) for v in centre_xyz)
    sx, sy, sz = (int(v) for v in shift_xyz)
    if lock_xy:
        sx = sy = 0
    return cx - sx, cy - sy, cz - sz


def build_landmarks(
    channels: list[LandmarkChannel],
    centre_xyz: tuple[int, int, int],
    lock_xy: bool = True,
    reference_time_point: int | None = None,
) -> dict[str, Any]:
    """Build the landmarks document (same structure and key order as LuxViewer's)."""
    if not channels:
        raise ValueError("No channels to write")
    refs = [c for c in channels if c.is_reference]
    if len(refs) != 1:
        raise ValueError("Exactly one channel must be the reference")
    groups = []
    for c in channels:
        shift = (0, 0, 0) if c.is_reference else c.shift_xyz
        x, y, z = landmark_position(centre_xyz, shift, lock_xy)
        tp = c.time_point if reference_time_point is None else reference_time_point
        groups.append({
            "stacks": [str(c.stack)],
            "objectives": [str(c.objective)],
            "channels": [str(c.channel)],
            "cameras": [str(c.camera)],
            "time_points": [str(int(tp))],
            "landmarks": [
                {
                    "label": LANDMARK_LABEL,
                    "notes": str(c.wavelength),
                    "position": {
                        "type": "Point",
                        # Whole voxels, written as numbers with a decimal point
                        # like LuxViewer's own files.
                        "coordinates": [float(x), float(y), float(z)],
                    },
                }
            ],
        })
    return {"all_landmarks": groups}


def backup_path_for(path: Path, when: datetime | None = None) -> Path:
    """``landmarks.lmvx.json.bak_YYYYMMDD_HHMMSS`` (never an existing file)."""
    when = when or datetime.now()
    base = path.with_name(f"{path.name}.bak_{when.strftime('%Y%m%d_%H%M%S')}")
    out, n = base, 2
    while out.exists():
        out = base.with_name(f"{base.name}_{n}")
        n += 1
    return out


def write_landmarks(
    document: dict[str, Any],
    experiment_root: Path | str,
    when: datetime | None = None,
) -> tuple[Path, Path | None]:
    """Write ``landmarks.lmvx.json`` at *experiment_root*.

    An existing file is first copied to a timestamped backup. The new file is
    written to a temporary name and then moved into place, so a failed write
    never leaves a half-written landmarks file. Returns ``(path, backup)``.
    """
    root = Path(experiment_root)
    path = root / LANDMARKS_FILENAME
    backup = None
    if path.exists():
        backup = backup_path_for(path, when)
        shutil.copy2(path, backup)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path, backup


def write_log(
    experiment_root: Path | str,
    record: dict[str, Any],
) -> Path:
    """Write Shifter's own record of how the landmarks were made."""
    path = Path(experiment_root) / LOG_FILENAME
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def channels_from_raw(
    files: list[Any],
    shifts_xyz: dict[int, tuple[int, int, int]],
    reference_index: int,
    time_point: int,
    wavelengths: dict[int, str] | None = None,
) -> list[LandmarkChannel]:
    """:class:`LandmarkChannel` list for loaded raw files (``RawChannelFile``).

    *shifts_xyz* maps the loader index to its ``(x, y, z)`` shift.
    *wavelengths* overrides the wavelength of a loader index (e.g. typed in by
    the user when the metadata had none).
    """
    wavelengths = wavelengths or {}
    out = []
    for i, rf in enumerate(files):
        out.append(LandmarkChannel(
            stack=rf.stack,
            objective=rf.objective,
            camera=rf.camera,
            channel=rf.channel,
            time_point=time_point,
            wavelength=wavelengths.get(i, rf.wavelength),
            shift_xyz=tuple(int(v) for v in shifts_xyz.get(i, (0, 0, 0))),
            is_reference=(i == reference_index),
        ))
    return out


def log_record(
    *,
    experiment_root: Path | str,
    channels: list[LandmarkChannel],
    centre_xyz: tuple[int, int, int],
    lock_xy: bool,
    reference_time_point: int,
    landmarks_path: Path,
    backup_path: Path | None,
    registration: dict[str, Any] | None = None,
    source: str = "gui",
) -> dict[str, Any]:
    """Shifter's record of a landmarks export (written next to the landmarks file)."""
    from shifter import __version__

    return {
        "written": datetime.now().isoformat(timespec="seconds"),
        "software_version": __version__,
        "source": source,
        "experiment_folder": str(experiment_root),
        "landmarks_file": str(landmarks_path),
        "backup_of_previous_file": str(backup_path) if backup_path else None,
        "tile": channels[0].stack if channels else None,
        "reference_time_point": int(reference_time_point),
        "lock_xy": bool(lock_xy),
        "centre_voxel_xyz": [int(v) for v in centre_xyz],
        "rule": "landmark = centre - shift (whole voxels); locked axes equal the reference",
        "channels": [
            {
                "channel": c.channel,
                "wavelength": c.wavelength,
                "is_reference": c.is_reference,
                "shift_xyz_voxels": [int(v) for v in c.shift_xyz],
                "landmark_xyz": list(landmark_position(
                    centre_xyz, (0, 0, 0) if c.is_reference else c.shift_xyz, lock_xy
                )),
            }
            for c in channels
        ],
        "registration": registration,
    }
