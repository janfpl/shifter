"""Tests for raw-experiment scanning, the tile picker helpers and landmarks output.

Builds a small synthetic Luxendo raw experiment (a 3x2 tile grid with one
tile missing, three channels, two timepoints) laid out like the real thing::

    <exp>/raw/stack_4-x00-y00_channel_0-561_obj_right/Cam_right_00000.lux.h5
                                                     Cam_right_00000.json
                                                     mip/Cam_right_00000.max.{x,y,z}.jpg

Runnable via pytest, or standalone::

    python -m shifter.tests.test_raw_landmarks
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

os.environ.setdefault("SHIFTER_DISABLE_GPU", "1")

from shifter import headless
from shifter.landmarks import (
    LANDMARK_LABEL,
    LANDMARKS_FILENAME,
    LandmarkChannel,
    build_landmarks,
    centre_voxel,
    landmark_position,
    write_landmarks,
)
from shifter.raw_scanner import (
    centre_tile,
    find_raw_dir,
    is_raw_experiment,
    scan_raw_experiment,
    tile_layout,
    wavelength_from_metadata,
)
from shifter.tests.test_h5 import _apply_shift, _make_blob_volume
from shifter.mosaic import (
    composite_rgb,
    orient_side,
    orient_xy,
    stack_brightness,
    thumbnail_for,
)

# channel index -> (folder wavelength, laser on, brightness scale, applied shift ZYX)
CHANNELS = {
    "0": ("561", 561, 1.0, (0, 0, 0)),
    "1": ("488", 488, 0.6, (5, 0, 0)),
    "2": ("642", 642, 0.4, (-4, 0, 0)),
}
# 3 x 2 grid of stage positions, tile x02-y01 missing.
TILES = ["4-x00-y00", "4-x01-y00", "4-x02-y00", "4-x00-y01", "4-x01-y01"]
VOX = (0.325, 0.325, 1.0)
TILE_UM = 400.0  # stage step between tiles


def _metadata(stack: str, ch: str, wavelength: int, shape_zyx, lasers: bool = True,
              description: str | None = None) -> dict:
    nz, ny, nx = shape_zyx
    import re
    m = re.search(r"x(\d+)-y(\d+)", stack)
    gx, gy = (int(m[1]), int(m[2])) if m else (0, 0)
    # Like the real data: stage x moves along sample Y, stage y along sample X.
    stage_x, stage_y = -60000.0 + gx * TILE_UM, 2000.0 + gy * TILE_UM
    meta = {
        "processingInformation": {
            "time_point": "0",
            "channel": ch,
            "stack": stack,
            "objective": "right",
            "camera": "right",
            "voxel_size_um": {"width": VOX[0], "height": VOX[1], "depth": VOX[2]},
            "image_size_vx": {"width": nx, "height": ny, "depth": nz},
            "affine_to_sample": [
                {"matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                 "translation": [-(nx - 1) / 2, -(ny - 1) / 2, 0.0]},
                {"matrix": [[VOX[0], 0, 0], [0, VOX[1], 0], [0, 0, -VOX[2]]],
                 "translation": [stage_y, stage_x, -2700.0]},
                {"matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "translation": [0, 0, 0]},
            ],
        },
        "metaData": {"lasers": [
            {"name": f"{w}nm", "wavelength_nm": w, "on": lasers and w == wavelength}
            for w in (488, 561, 642)
        ]},
    }
    if description is not None:
        meta["processingInformation"]["channel_description"] = description
    return meta


def _write_mips(folder: Path, stem: str, data: np.ndarray) -> None:
    import tifffile
    from PIL import Image

    mip = folder / "mip"
    mip.mkdir(exist_ok=True)
    for axis, proj in (("z", data.max(0)), ("y", data.max(1)), ("x", data.max(2))):
        # JPGs are contrast-stretched per image, like Luxendo's; TIFFs keep counts.
        img = (proj.astype(np.float64) / max(1, proj.max()) * 255).astype(np.uint8)
        Image.fromarray(img).save(mip / f"{stem}.max.{axis}.jpg", quality=90)
        tifffile.imwrite(mip / f"{stem}.max.{axis}.tiff", proj)


def make_raw_experiment(root: Path, time_points=(0, 1), lasers: bool = True,
                        tiles=TILES) -> np.ndarray:
    """Write a synthetic raw experiment under *root*; returns the base volume."""
    base = _make_blob_volume(np.random.default_rng(3))
    raw = root / "raw"
    for stack in tiles:
        for ch, (wl_name, wl, scale, shift) in CHANNELS.items():
            d = raw / f"stack_{stack}_channel_{ch}-{wl_name}_obj_right"
            d.mkdir(parents=True)
            data = (base.astype(np.float64) * scale).astype(np.uint16)
            data = _apply_shift(data, shift)
            for tp in time_points:
                stem = f"Cam_right_{tp:05d}"
                with h5py.File(d / f"{stem}.lux.h5", "w") as f:
                    f.create_dataset("Data", data=data, chunks=(32, 64, 64))
                (d / f"{stem}.json").write_text(json.dumps(
                    _metadata(stack, ch, wl, data.shape, lasers=lasers)))
                _write_mips(d, stem, data)
    (root / "processed").mkdir()
    return base


# --------------------------------------------------------------------------- #
# Scanning
# --------------------------------------------------------------------------- #

def test_scan_raw_experiment() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "2026-12-01_114610"
        make_raw_experiment(root)
        assert is_raw_experiment(root)
        assert find_raw_dir(root / "raw") == (root, root / "raw")
        assert not is_raw_experiment(root / "processed")

        exp = scan_raw_experiment(root)
        assert exp.root == root
        assert [t.stack for t in exp.tiles] == sorted(TILES)
        assert exp.channels == ["0", "1", "2"]
        assert exp.time_points == [0, 1]
        assert [exp.wavelength(c) for c in exp.channels] == ["561", "488", "642"]
        assert not exp.warnings, exp.warnings

        files = exp.tile("4-x01-y00").channel_files(1)
        assert [f.channel for f in files] == ["0", "1", "2"]
        f = files[0]
        assert f.path.name == "Cam_right_00001.lux.h5"
        assert (f.stack, f.objective, f.camera, f.time_point) == ("4-x01-y00", "right", "right", 1)
        assert f.wavelength_source == "laser state"
        assert f.voxel_size_um == VOX
        assert f.image_size_vx == (256, 256, 100)
        assert f.mip_path("z").is_file()
        assert "5 tile(s)" in exp.summary()


def test_wavelength_fallbacks() -> None:
    on = {"metaData": {"lasers": [{"wavelength_nm": 561, "on": True},
                                  {"wavelength_nm": 488, "on": False}]}}
    assert wavelength_from_metadata(on, "999") == ("561", "laser state")
    # Laser state wins over a (possibly stale) channel description.
    on["processingInformation"] = {"channel_description": "GFP"}
    assert wavelength_from_metadata(on)[0] == "561"

    none_on = {"metaData": {"lasers": [{"wavelength_nm": 561, "on": False}]},
               "processingInformation": {"channel_description": "642"}}
    assert wavelength_from_metadata(none_on, "488") == ("642", "channel description")
    none_on["processingInformation"] = {}
    assert wavelength_from_metadata(none_on, "488") == ("488", "folder name")
    assert wavelength_from_metadata(none_on, "") == ("", "")

    two_on = {"metaData": {"lasers": [{"wavelength_nm": 561, "on": True},
                                      {"wavelength_nm": 488, "on": True}]}}
    assert wavelength_from_metadata(two_on, "561") == ("561", "folder name")


def test_scan_without_laser_state_uses_folder_name() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "exp"
        make_raw_experiment(root, time_points=(0,), lasers=False, tiles=["1"])
        exp = scan_raw_experiment(root)
        f = exp.tiles[0].channel_files(0)[1]
        assert (f.wavelength, f.wavelength_source) == ("488", "folder name")


def test_layout_and_centre_tile() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "exp"
        make_raw_experiment(root, time_points=(0,))
        exp = scan_raw_experiment(root)

        grid = tile_layout(exp.tiles, "grid")
        assert grid["4-x00-y00"] == (0, 0) and grid["4-x01-y01"] == (1, 1)
        # Stage layout: stage x runs along sample Y, so the x index becomes the row.
        stage = tile_layout(exp.tiles, "stage")
        assert stage["4-x00-y00"] == (0, 0)
        assert stage["4-x02-y00"] == (0, 2)
        assert stage["4-x00-y01"] == (1, 0)
        assert len(set(stage.values())) == len(exp.tiles)

        # Positions: x index 0..2 (mean 0.8), y index 0..1 (mean 0.4) -> x01-y00.
        assert centre_tile(exp.tiles).stack == "4-x01-y00"


def test_centre_tile_tie_is_repeatable() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "exp"
        make_raw_experiment(root, time_points=(0,), tiles=["4-x00-y00", "4-x01-y00"])
        exp = scan_raw_experiment(root)
        assert centre_tile(exp.tiles).stack == "4-x00-y00"
        assert centre_tile(list(reversed(exp.tiles))).stack == "4-x00-y00"


# --------------------------------------------------------------------------- #
# Tile picker image helpers
# --------------------------------------------------------------------------- #

def test_composite_colours_and_gain() -> None:
    a = np.full((4, 5), 0.5, np.float32)
    b = np.full((4, 6), 0.25, np.float32)
    rgb = composite_rgb([a, None, b], [(1, 0, 1), (1, 1, 0), (0, 1, 1)], gain=2.0)
    assert rgb.shape == (4, 5, 3) and rgb.dtype == np.uint8
    # magenta 0.5*2 + cyan 0.25*2 -> R=1.0, G=0.5, B=1.0 (clipped)
    assert tuple(rgb[0, 0]) == (255, 127, 255)
    assert composite_rgb([None], [(1, 1, 1)]) is None


def test_orientation_helpers() -> None:
    img = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert np.array_equal(orient_xy(img, (0, 1, 0)), img[:, ::-1])
    assert np.array_equal(orient_xy(img, (1, 0, 0)), img.T)
    # Side view: Z (depth 2) along the columns gets moved to the rows, then
    # stretched 3x for a 3:1 Z/XY voxel ratio.
    side = np.zeros((6, 2), np.float32)  # 6 lateral x 2 depth
    out = orient_side(side, depth=2, lateral=6, z_ratio=3.0)
    assert out.shape == (6, 6)


def test_thumbnails_from_jpgs() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "exp"
        make_raw_experiment(root, time_points=(0,), tiles=["1"])
        rf = scan_raw_experiment(root).tiles[0].channel_files(0)[0]
        xy = thumbnail_for(rf, "XY")
        assert xy.shape == (256, 256) and 0 <= xy.min() and xy.max() <= 1
        xz = thumbnail_for(rf, "XZ")
        # 100 planes at 1.0 µm vs 0.325 µm pixels -> ~308 rows, 256 columns.
        assert xz.shape[1] == 256 and abs(xz.shape[0] - 308) <= 1


def test_stack_brightness_from_tiff_mips() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "exp"
        make_raw_experiment(root, time_points=(0,), tiles=["1"])
        files = scan_raw_experiment(root).tiles[0].channel_files(0)
        b = [stack_brightness(f) for f in files]
        assert int(np.argmax(b)) == 0  # 561 has scale 1.0
        files[0].mip_path("z", "tiff").unlink()
        assert stack_brightness(files[0]) is None


# --------------------------------------------------------------------------- #
# Landmarks
# --------------------------------------------------------------------------- #

def test_landmark_sign_matches_hand_placed_points() -> None:
    # Real data: Shifter found 488 +44 and 642 -33 vs 561; the hand-placed
    # landmarks were 44 below and 34 above 561 in Z.
    centre = centre_voxel((999, 2048, 2048))
    assert centre == (1024, 1024, 499)
    z561 = landmark_position(centre, (0, 0, 0))[2]
    assert landmark_position(centre, (0, 0, 44))[2] - z561 == -44
    assert landmark_position(centre, (0, 0, -33))[2] - z561 == 33


def test_lock_xy() -> None:
    assert landmark_position((10, 20, 30), (3, -2, 5), lock_xy=True) == (10, 20, 25)
    assert landmark_position((10, 20, 30), (3, -2, 5), lock_xy=False) == (7, 22, 25)


def _example_channels() -> list[LandmarkChannel]:
    return [
        LandmarkChannel("4-x00-y01", "right", "right", "0", 0, "561", (0, 0, 0), True),
        LandmarkChannel("4-x00-y01", "right", "right", "1", 0, "488", (2, 1, 46)),
        LandmarkChannel("4-x00-y01", "right", "right", "2", 0, "642", (0, 0, -25)),
    ]


def test_build_landmarks_matches_luxviewer_format() -> None:
    doc = build_landmarks(_example_channels(), (1024, 1024, 661), lock_xy=True,
                          reference_time_point=3)
    assert list(doc) == ["all_landmarks"]
    groups = doc["all_landmarks"]
    assert len(groups) == 3
    g = groups[1]
    assert list(g) == ["stacks", "objectives", "channels", "cameras", "time_points", "landmarks"]
    assert g["stacks"] == ["4-x00-y01"] and g["channels"] == ["1"]
    assert g["objectives"] == ["right"] and g["cameras"] == ["right"]
    assert g["time_points"] == ["3"]
    lm = g["landmarks"][0]
    assert list(lm) == ["label", "notes", "position"]
    assert lm["label"] == LANDMARK_LABEL == "LM_01"
    assert lm["notes"] == "488"
    assert lm["position"] == {"type": "Point", "coordinates": [1024.0, 1024.0, 615.0]}
    assert groups[0]["landmarks"][0]["position"]["coordinates"] == [1024.0, 1024.0, 661.0]
    assert groups[2]["landmarks"][0]["position"]["coordinates"] == [1024.0, 1024.0, 686.0]

    unlocked = build_landmarks(_example_channels(), (1024, 1024, 661), lock_xy=False)
    assert unlocked["all_landmarks"][1]["landmarks"][0]["position"]["coordinates"] == [
        1022.0, 1023.0, 615.0]


def test_write_landmarks_backs_up_existing() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        doc = build_landmarks(_example_channels(), (5, 5, 5))
        path, backup = write_landmarks(doc, root)
        assert path == root / LANDMARKS_FILENAME and backup is None
        assert json.loads(path.read_text()) == doc

        path.write_text('{"all_landmarks": []}')
        when = datetime(2026, 12, 8, 9, 15, 0)
        path2, backup = write_landmarks(doc, root, when=when)
        assert backup.name == "landmarks.lmvx.json.bak_20261208_091500"
        assert backup.read_text() == '{"all_landmarks": []}'
        assert json.loads(path2.read_text()) == doc
        # A second backup in the same second gets a new name, not an overwrite.
        _, backup2 = write_landmarks(doc, root, when=when)
        assert backup2 != backup and backup.exists()
        assert not list(root.glob("*.tmp"))


# --------------------------------------------------------------------------- #
# Headless raw mode
# --------------------------------------------------------------------------- #

def _run_headless_raw(**kw) -> tuple[Path, dict]:
    d = tempfile.mkdtemp()
    root = Path(d) / "exp"
    make_raw_experiment(root, time_points=(0, 1))
    path = headless.process_raw_experiment(
        root, search_z=8, roi_y=64, use_gpu=False, **kw)
    return root, json.loads(path.read_text())


def test_headless_raw_writes_landmarks() -> None:
    root, doc = _run_headless_raw(ref_time_point=1)
    groups = {g["channels"][0]: g for g in doc["all_landmarks"]}
    assert set(groups) == {"0", "1", "2"}
    coords = {c: g["landmarks"][0]["position"]["coordinates"] for c, g in groups.items()}
    # 256 x 256 x 100 stack: centre (128, 128, 50).
    # 561 is brightest -> reference at the centre; 488 content was moved +5 in Z,
    # 642 content -4, so their landmarks sit +5 / -4 from the reference.
    assert coords["0"] == [128.0, 128.0, 50.0]
    assert coords["1"] == [128.0, 128.0, 55.0]
    assert coords["2"] == [128.0, 128.0, 46.0]
    for c, g in groups.items():
        assert g["stacks"] == ["4-x01-y00"], g  # centre tile
        assert g["time_points"] == ["1"]
        assert g["landmarks"][0]["notes"] == CHANNELS[c][0]
    log = json.loads((root / "shifter_landmarks_log.json").read_text())
    assert log["tile"] == "4-x01-y00" and log["lock_xy"] is True
    assert log["reference_time_point"] == 1


def test_headless_raw_bad_timepoint() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "exp"
        make_raw_experiment(root, time_points=(0,), tiles=["1"])
        try:
            headless.process_raw_experiment(root, ref_time_point=7, search_z=8, use_gpu=False)
        except ValueError as exc:
            assert "Available: 0" in str(exc)
        else:
            raise AssertionError("expected ValueError")


def test_headless_main_auto_detects_raw() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "exp"
        make_raw_experiment(root, time_points=(0,), tiles=["1"])
        (root / LANDMARKS_FILENAME).write_text("{}")
        rc = headless.main([str(root), "--z-range", "8", "--roi-y", "64"])
        assert rc == 0
        doc = json.loads((root / LANDMARKS_FILENAME).read_text())
        assert len(doc["all_landmarks"]) == 3
        assert len(list(root.glob(LANDMARKS_FILENAME + ".bak_*"))) == 1
        # No shifted copy of the data is written in raw mode.
        assert not list(Path(d).glob("*_shifted"))


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {exc!r}")
    sys.exit(1 if failures else 0)
