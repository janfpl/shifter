"""Display tiling, low-res-first navigation and shifted main view.

The GUI part drives the real dock widget against synthetic Luxendo-style H5
files in napari's canvas-free ``ViewerModel``. Skipped when Qt or napari
cannot start.

    python -m pytest shifter/tests/test_progressive.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("SHIFTER_DISABLE_GPU", "1")

from shifter.data_loader import display_chunks  # noqa: E402
from shifter.progressive import COMPANION_SUFFIX, _camera, choose_level  # noqa: E402


# --------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------- #

def test_display_chunks_align_to_storage_chunks() -> None:
    # 64^3 storage chunks: keep the depth, grow XY to >= 256 in whole chunks.
    assert display_chunks((500, 4000, 6000), (64, 64, 64)) == (64, 256, 256)
    # Storage chunks that do not divide 256 stay whole (no chunk is split).
    assert display_chunks((500, 4000, 6000), (16, 100, 300)) == (16, 300, 300)
    # Contiguous data: one plane at a time, 1024-pixel tiles.
    assert display_chunks((500, 4000, 6000), None) == (1, 1024, 1024)
    # Never larger than the data.
    assert display_chunks((10, 100, 50), (64, 64, 64)) == (10, 100, 50)


def test_choose_level() -> None:
    shapes = [(64, 4096, 4096), (64, 2048, 2048), (32, 1024, 1024), (16, 512, 512)]
    assert choose_level(shapes, 1536) == 2
    assert choose_level(shapes, 4096) == 0
    assert choose_level(shapes, 100) == 3  # nothing fits -> coarsest


# --------------------------------------------------------------------- #
# Synthetic data
# --------------------------------------------------------------------- #

def _write_channel(path: Path, seed: int) -> None:
    import h5py

    rng = np.random.default_rng(seed)
    data = rng.integers(0, 1000, (32, 512, 512), dtype=np.uint16)
    with h5py.File(path, "w") as f:
        f.create_dataset("Data", data=data, chunks=(16, 64, 64))
        level = data
        for fw, fh, fd in ((2, 2, 1), (4, 4, 2), (8, 8, 4)):
            lvl = data[::fd, ::fh, ::fw]
            f.create_dataset(f"Data_{fw}_{fh}_{fd}", data=lvl, chunks=True)
            level = lvl
        assert level.shape == (8, 64, 64)


@pytest.fixture(scope="module")
def qapp():
    try:
        from qtpy.QtWidgets import QApplication
        from napari.components import ViewerModel  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Qt/napari unavailable: {exc}")
    return QApplication.instance() or QApplication([])


def _wait(qapp, cond, timeout=5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    qapp.processEvents()
    return cond()


@pytest.fixture
def loaded(qapp, tmp_path, monkeypatch):
    from napari.components import ViewerModel
    from qtpy import QtWidgets

    from shifter.widget import ChromaticShiftWidget

    for i in range(2):
        _write_channel(tmp_path / f"ch{i}.lux.h5", seed=i)

    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getExistingDirectory",
        staticmethod(lambda *a, **k: str(tmp_path)),
    )
    viewer = ViewerModel()
    w = ChromaticShiftWidget(viewer)
    # Companion: the 256-pixel level (index 1) with max_pixels=300.
    w._progressive.max_pixels = 300
    w._progressive.pause_ms = 30
    w._on_select_directory()
    w._on_load_data()
    yield viewer, w
    w._progressive.detach()


def _parents(viewer):
    return [l for l in viewer.layers if l.name.startswith("ch") and COMPANION_SUFFIX not in l.name]


def _companions(viewer):
    return [l for l in viewer.layers if COMPANION_SUFFIX in l.name]


# --------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------- #

def test_layers_use_display_tiles_and_get_companions(qapp, loaded) -> None:
    viewer, w = loaded
    parents, comps = _parents(viewer), _companions(viewer)
    assert len(parents) == 2 and len(comps) == 2
    assert all(l.multiscale for l in parents)
    # Full-res display level is tiled to the file's chunks, not 64 planes.
    assert parents[0].data[0].chunksize == (16, 256, 256)
    # Processing arrays are untouched.
    assert w.loaders[0].dask_array.chunksize == (32, 512, 512)
    # Companions start hidden, sit on level 1 and are scaled to match.
    assert all(not c.visible for c in comps)
    assert comps[0].data.shape == (32, 256, 256)
    np.testing.assert_allclose(comps[0].scale, (1.0, 2.0, 2.0))
    # ...and are read into RAM in the background.
    assert _wait(qapp, lambda: all(isinstance(c.data, np.ndarray) for c in comps))


def test_navigation_swaps_to_low_res_then_back(qapp, loaded) -> None:
    viewer, w = loaded
    parents, comps = _parents(viewer), _companions(viewer)

    _camera(viewer).zoom = _camera(viewer).zoom * 3
    assert all(not p.visible for p in parents)
    assert all(c.visible for c in comps)

    assert _wait(qapp, lambda: all(p.visible for p in parents))
    assert all(not c.visible for c in comps)
    assert all(p.opacity == 1.0 for p in parents)

    # A layer the user hid stays hidden through a swap.
    parents[1].visible = False
    viewer.dims.set_current_step(0, 5)
    assert comps[1].visible is False and comps[0].visible is True
    assert _wait(qapp, lambda: parents[0].visible)
    assert parents[1].visible is False


def test_async_refine_keeps_low_res_until_loaded(qapp, loaded, monkeypatch) -> None:
    from shifter import progressive

    viewer, w = loaded
    parents, comps = _parents(viewer), _companions(viewer)
    monkeypatch.setattr(progressive, "_async_enabled", lambda: True)

    _camera(viewer).zoom = _camera(viewer).zoom * 2
    # Pretend napari's background slice has not arrived yet.
    for p in parents:
        monkeypatch.setattr(type(p), "loaded", property(lambda self: self._fake_loaded), raising=False)
        p._fake_loaded = False
    assert _wait(qapp, lambda: all(p.visible for p in parents))
    # Full-res is shown but transparent, low-res still on screen.
    assert all(p.opacity == 0.0 for p in parents)
    assert all(c.visible for c in comps)

    for p in parents:
        p._fake_loaded = True
        p.events.loaded()
    assert all(p.opacity == 1.0 for p in parents)
    assert all(not c.visible for c in comps)


def test_shifts_move_main_view_and_companions(qapp, loaded) -> None:
    viewer, w = loaded
    parents, comps = _parents(viewer), _companions(viewer)
    moving = 1 - w.shift_manager.reference_index

    w.shift_table.cellWidget(moving, 4).setValue(5)   # Z
    w.shift_table.cellWidget(moving, 2).setValue(-3)  # X
    assert tuple(parents[moving].translate) == (5.0, 0.0, -3.0)
    assert tuple(parents[1 - moving].translate) == (0.0, 0.0, 0.0)

    _camera(viewer).zoom = _camera(viewer).zoom * 2  # companion synced on swap
    assert tuple(comps[moving].translate) == (5.0, 0.0, -3.0)
    assert _wait(qapp, lambda: all(p.visible for p in parents))

    w.chk_shift_main_view.setChecked(False)
    assert tuple(parents[moving].translate) == (0.0, 0.0, 0.0)
    w.chk_shift_main_view.setChecked(True)
    assert tuple(parents[moving].translate) == (5.0, 0.0, -3.0)

    # Reloading the pyramid range keeps shifts and does not duplicate companions.
    w._on_apply_pyramid_range()
    assert tuple(_parents(viewer)[moving].translate) == (5.0, 0.0, -3.0)
    assert len(_companions(viewer)) == 2


def test_toggle_low_res_and_layer_removal(qapp, loaded) -> None:
    viewer, w = loaded
    w.chk_lowres_nav.setChecked(False)
    assert _companions(viewer) == []
    _camera(viewer).zoom = _camera(viewer).zoom * 2
    assert all(p.visible for p in _parents(viewer))

    w.chk_lowres_nav.setChecked(True)
    assert len(_companions(viewer)) == 2

    # Deleting a channel layer by hand also removes its companion.
    viewer.layers.remove(_parents(viewer)[0])
    assert len(_companions(viewer)) == 1


def test_reentrant_dims_event_does_not_lose_a_channel(qapp, loaded) -> None:
    """Showing a layer can make napari emit dims events mid-restore.

    That re-entrant event must not be mistaken for a new interaction that
    records the (temporarily hidden) channel as user-hidden.
    """
    viewer, w = loaded
    parents = _parents(viewer)

    def poke(event=None):
        viewer.dims.events.current_step(value=viewer.dims.current_step)

    parents[0].events.visible.connect(poke)
    try:
        _camera(viewer).zoom = _camera(viewer).zoom * 2
        assert _wait(qapp, lambda: all(p.visible for p in parents))
        qapp.processEvents()
        assert all(p.visible for p in parents)
    finally:
        parents[0].events.visible.disconnect(poke)


def test_preview_mip_with_shifted_main_view(qapp, loaded, monkeypatch) -> None:
    """MIP preview still works when channel layers are translated by a shift."""
    from qtpy.QtWidgets import QMessageBox

    viewer, w = loaded
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: 0))
    moving = 1 - w.shift_manager.reference_index
    monkeypatch.setattr(w, "_get_roi_bounds", lambda: (100, 200, 100, 200))
    w.spin_z_start.setValue(4)
    w.spin_z_end.setValue(20)
    w._on_load_preview()
    assert w._mip_channel_layer_names
    assert w._mip_crosshair_name in viewer.layers

    # A negative Z shift makes the world Z range start below 0; the crosshair
    # must follow world Z, not the slider index.
    w.shift_table.cellWidget(moving, 4).setValue(-6)
    assert viewer.dims.range[0].start < 0
    viewer.dims.set_point(0, 10)
    cross = viewer.layers[w._mip_crosshair_name].data
    nz, ny, nx = w._mip_sub_dims
    xz_row = ny + w._mip_gap + (10 - 4)  # crosshair row in the XZ panel
    assert cross[xz_row, :nx].all()


def test_compute_ortho_views_uses_plane_at_z() -> None:
    from shifter.mip_panel import compute_ortho_views

    vol = np.arange(4 * 3 * 2, dtype=np.uint16).reshape(4, 3, 2)
    xy, xz, yz = compute_ortho_views(vol, 2)
    np.testing.assert_array_equal(xy, vol[2])
    np.testing.assert_array_equal(xz, vol.max(axis=1))
    np.testing.assert_array_equal(yz, vol.max(axis=2).T)
    np.testing.assert_array_equal(compute_ortho_views(vol, 99)[0], vol[3])  # clamped
    np.testing.assert_array_equal(compute_ortho_views(vol, -5)[0], vol[0])


def test_mip_xy_panel_follows_z_slider_and_z_shift(qapp, loaded, monkeypatch) -> None:
    from qtpy.QtWidgets import QMessageBox

    from shifter.utils import apply_integer_shift

    viewer, w = loaded
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: 0))
    moving = 1 - w.shift_manager.reference_index
    monkeypatch.setattr(w, "_get_roi_bounds", lambda: (100, 200, 100, 200))
    w.spin_z_start.setValue(4)
    w.spin_z_end.setValue(20)
    viewer.dims.set_point(0, 10)
    w._on_load_preview()

    def xy_panel(ch):
        _nz, ny, nx = w._mip_sub_dims
        return viewer.layers[w._mip_channel_layer_names[ch]].data[:ny, :nx]

    raw = w._raw_subvolumes[moving]
    np.testing.assert_array_equal(xy_panel(moving), raw[10 - 4])

    viewer.dims.set_point(0, 15)
    np.testing.assert_array_equal(xy_panel(moving), raw[15 - 4])

    # A Z shift changes the XY plane shown (it would not change a Z-MIP).
    w.shift_table.cellWidget(moving, 4).setValue(3)
    expected = apply_integer_shift(raw, (3, 0, 0))[15 - 4]
    np.testing.assert_array_equal(xy_panel(moving), expected)
    assert not np.array_equal(expected, raw[15 - 4])
