"""Offscreen test of the GUI's raw-data -> landmarks workflow.

Drives the real dock widget against a synthetic raw experiment, with napari's
canvas-free ``ViewerModel`` and modal dialogs replaced by stubs. Skipped when
Qt or napari cannot start (e.g. no display libraries).

    python -m pytest shifter/tests/test_raw_gui.py
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("SHIFTER_DISABLE_GPU", "1")


@pytest.fixture(scope="module")
def qapp():
    try:
        from qtpy.QtWidgets import QApplication
        from napari.components import ViewerModel  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Qt/napari unavailable: {exc}")
    return QApplication.instance() or QApplication([])


def test_picker_and_landmarks_workflow(qapp, monkeypatch) -> None:
    from napari.components import ViewerModel
    from qtpy import QtWidgets
    from qtpy.QtWidgets import QDialog, QMessageBox

    from shifter import tile_picker
    from shifter.raw_scanner import scan_raw_experiment
    from shifter.registration_runner import register_channels
    from shifter.tests.test_raw_landmarks import make_raw_experiment
    from shifter.widget import ChromaticShiftWidget

    root = Path(tempfile.mkdtemp()) / "exp"
    make_raw_experiment(root, time_points=(0, 1))

    # The picker on its own: centre tile preselected, all thumbnails load.
    exp = scan_raw_experiment(root)
    dlg = tile_picker.TilePickerDialog(exp, time_point=1)
    dlg._loader.wait()
    qapp.processEvents()
    assert dlg.centre.stack == "4-x01-y00"
    assert dlg.selected_tile.stack == "4-x01-y00"
    assert all(not b.icon().isNull() for b in dlg._buttons.values())
    dlg.done(0)

    viewer = ViewerModel()
    w = ChromaticShiftWidget(viewer)
    w.combo_mode.setCurrentIndex(1)
    assert w._mode == "raw"
    assert w._landmarks_group.isVisibleTo(w) and not w._export_group.isVisibleTo(w)
    assert not w.spin_sr_xy.isEnabled() and w.spin_sr_xy.value() == 0

    class FakePicker:
        def __init__(self, exp, time_point=None, selected_stack=None, parent=None):
            self.selected_tile = exp.tile("4-x01-y00")
            self.time_point = 1

        def exec(self):
            return QDialog.Accepted

    monkeypatch.setattr(tile_picker, "TilePickerDialog", FakePicker)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(root)))
    w._on_select_raw_folder()

    assert w.combo_raw_tp.currentData() == 1
    assert [w.shift_manager[i].filename for i in range(3)] == ["561", "488", "642"]
    assert w.shift_manager.reference_index == 0  # brightest by TIFF MIP
    assert [l.name for l in viewer.layers] == ["ch0_561", "ch1_488", "ch2_642"]
    assert [l.colormap.name for l in viewer.layers] == ["magenta", "yellow", "cyan"]

    results = register_channels(
        w.loaders, 0, [1, 2], "Mutual Information", {}, 0, 8,
        (64, 192, 0, 256), 0, 100, False, False, False,
    )
    w._on_reg_finished(results)
    rows = [[w.landmark_table.item(r, c).text() for c in range(4)]
            for r in range(w.landmark_table.rowCount())]
    assert rows[1][2:] == ["+0, +0, -5", "128, 128, 55"]
    assert rows[2][2:] == ["+0, +0, +4", "128, 128, 46"]

    (root / "landmarks.lmvx.json").write_text("{}")
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    w._on_write_landmarks()
    doc = json.loads((root / "landmarks.lmvx.json").read_text())
    got = [(g["channels"][0], g["time_points"][0], g["landmarks"][0]["notes"],
            g["landmarks"][0]["position"]["coordinates"]) for g in doc["all_landmarks"]]
    assert got == [
        ("0", "1", "561", [128.0, 128.0, 50.0]),
        ("1", "1", "488", [128.0, 128.0, 55.0]),
        ("2", "1", "642", [128.0, 128.0, 46.0]),
    ]
    assert len(list(root.glob("landmarks.lmvx.json.bak_*"))) == 1
    assert (root / "shifter_landmarks_log.json").is_file()

    # Unlocking enables the XY search; relocking forces it back to 0.
    w.chk_lock_xy.setChecked(False)
    assert w.spin_sr_xy.isEnabled() and w.spin_sr_xy.value() > 0
    w.chk_lock_xy.setChecked(True)
    assert not w.spin_sr_xy.isEnabled() and w.spin_sr_xy.value() == 0

    # Changing the reference timepoint reloads the tile at that timepoint.
    w.combo_raw_tp.setCurrentIndex(0)
    assert w.loaders[0].path.name == "Cam_right_00000.lux.h5"

    # Back to fused mode: data unloaded, fused XY default restored.
    w.combo_mode.setCurrentIndex(0)
    assert not w.loaders and w._export_group.isVisibleTo(w)
    assert w.spin_sr_xy.isEnabled() and w.spin_sr_xy.value() == 0
