"""Mosaic tile picker for raw Luxendo acquisitions.

Shows every tile of a raw experiment as a colour composite of the MIP JPGs
Luxendo already wrote next to each stack (``mip/Cam_*_NNNNN.max.{x,y,z}.jpg``),
laid out by stage position. The user picks one tile; all of its channels are
then loaded into the viewer.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from qtpy.QtCore import QSize, Qt, QThread, Signal
from qtpy.QtGui import QIcon, QImage, QPixmap
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from shifter.mosaic import channel_colour, composite_rgb, thumbnail_for
from shifter.raw_scanner import (
    MIP_VIEWS,
    RawChannelFile,
    RawExperiment,
    RawTile,
    centre_tile,
    tile_layout,
)

logger = logging.getLogger(__name__)


def _rgb_to_pixmap(rgb: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(rgb)
    h, w, _ = rgb.shape
    qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class _ThumbnailLoader(QThread):
    """Loads MIP thumbnails in the background, one tile at a time."""

    tile_ready = Signal(str)  # stack name

    def __init__(self, jobs: list[tuple[str, list[RawChannelFile]]], view: str,
                 cache: dict[tuple, np.ndarray | None]) -> None:
        super().__init__()
        self.jobs = jobs
        self.view = view
        self.cache = cache
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        for stack, files in self.jobs:
            if self._stop:
                return
            for rf in files:
                key = (str(rf.path), self.view)
                if key not in self.cache:
                    try:
                        self.cache[key] = thumbnail_for(rf, self.view)
                    except Exception:  # noqa: BLE001 - one bad JPG must not stop the rest
                        logger.debug("Thumbnail failed for %s", rf.path, exc_info=True)
                        self.cache[key] = None
            self.tile_ready.emit(stack)


class _TileButton(QToolButton):
    double_clicked = Signal()

    def mouseDoubleClickEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        self.double_clicked.emit()
        super().mouseDoubleClickEvent(event)


class TilePickerDialog(QDialog):
    """Pick one tile of a raw experiment from a MIP mosaic.

    After ``exec()`` returns ``Accepted``, :attr:`selected_tile` and
    :attr:`time_point` hold the choice.
    """

    def __init__(
        self,
        experiment: RawExperiment,
        time_point: int | None = None,
        selected_stack: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Choose tile")
        self.resize(1100, 750)
        self.experiment = experiment
        tps = experiment.time_points
        self.time_point = time_point if time_point in tps else tps[0]
        self.centre = centre_tile(experiment.tiles)
        self.selected_tile: RawTile | None = (
            experiment.tile(selected_stack) if selected_stack else self.centre
        )
        self._cache: dict[tuple, np.ndarray | None] = {}
        self._loader: _ThumbnailLoader | None = None
        self._buttons: dict[str, _TileButton] = {}
        self._channels = experiment.channels
        self._build_ui()
        self._rebuild_grid()

    # ---- UI ---------------------------------------------------------- #

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Timepoint:"))
        self.combo_tp = QComboBox()
        for tp in self.experiment.time_points:
            self.combo_tp.addItem(f"{tp:05d}", tp)
        self.combo_tp.setCurrentIndex(self.experiment.time_points.index(self.time_point))
        self.combo_tp.currentIndexChanged.connect(self._on_tp_changed)
        bar.addWidget(self.combo_tp)

        bar.addWidget(QLabel("  View:"))
        self.combo_view = QComboBox()
        self.combo_view.addItems(list(MIP_VIEWS))
        self.combo_view.currentIndexChanged.connect(self._on_view_changed)
        bar.addWidget(self.combo_view)

        bar.addWidget(QLabel("  Layout:"))
        self.combo_layout = QComboBox()
        self.combo_layout.addItem("Stage positions", "stage")
        self.combo_layout.addItem("Grid indices (x right, y down)", "grid")
        self.combo_layout.currentIndexChanged.connect(self._rebuild_grid)
        bar.addWidget(self.combo_layout)

        bar.addWidget(QLabel("  Brightness:"))
        self.slider_gain = QSlider(Qt.Orientation.Horizontal)
        self.slider_gain.setRange(25, 400)
        self.slider_gain.setValue(100)
        self.slider_gain.setFixedWidth(120)
        self.slider_gain.valueChanged.connect(self._refresh_all)
        bar.addWidget(self.slider_gain)

        bar.addWidget(QLabel("  Tile size:"))
        self.slider_size = QSlider(Qt.Orientation.Horizontal)
        self.slider_size.setRange(60, 320)
        self.slider_size.setValue(150)
        self.slider_size.setFixedWidth(120)
        self.slider_size.valueChanged.connect(self._on_size_changed)
        bar.addWidget(self.slider_size)
        bar.addStretch()
        outer.addLayout(bar)

        chans = QHBoxLayout()
        chans.addWidget(QLabel("Channels:"))
        self._chan_checks: list[QCheckBox] = []
        for i, ch in enumerate(self._channels):
            wl = self.experiment.wavelength(ch)
            chk = QCheckBox(f"ch{ch}" + (f" {wl}" if wl else ""))
            chk.setChecked(True)
            r, g, b = (int(255 * v) for v in channel_colour(i))
            chk.setStyleSheet(f"QCheckBox {{ color: rgb({r},{g},{b}); font-weight: bold; }}")
            chk.toggled.connect(self._refresh_all)
            chans.addWidget(chk)
            self._chan_checks.append(chk)
        chans.addStretch()
        outer.addLayout(chans)

        body = QHBoxLayout()
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        body.addWidget(self._scroll, stretch=3)

        side = QVBoxLayout()
        self.lbl_preview = QLabel()
        self.lbl_preview.setMinimumSize(360, 360)
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setStyleSheet("background: black;")
        side.addWidget(self.lbl_preview)
        self.lbl_selected = QLabel()
        self.lbl_selected.setWordWrap(True)
        side.addWidget(self.lbl_selected)
        side.addStretch()
        body.addLayout(side, stretch=2)
        outer.addLayout(body, stretch=1)

        self.lbl_status = QLabel()
        self.lbl_status.setStyleSheet("color: #888;")
        outer.addWidget(self.lbl_status)

        btns = QHBoxLayout()
        btns.addStretch()
        self.btn_centre = QPushButton("Select centre tile")
        self.btn_centre.clicked.connect(lambda: self._select(self.centre.stack))
        btns.addWidget(self.btn_centre)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)
        btns.addWidget(self.btn_cancel)
        self.btn_load = QPushButton("Load tile")
        self.btn_load.setDefault(True)
        self.btn_load.clicked.connect(self.accept)
        btns.addWidget(self.btn_load)
        outer.addLayout(btns)

    # ---- grid ---------------------------------------------------------- #

    def _view(self) -> str:
        return self.combo_view.currentText()

    def _rebuild_grid(self) -> None:
        layout_mode = self.combo_layout.currentData() or "stage"
        positions = tile_layout(self.experiment.tiles, layout_mode)
        container = QWidget()
        grid = QGridLayout(container)
        grid.setSpacing(4)
        self._buttons.clear()
        cols = max(c for c, _ in positions.values()) + 1
        rows = max(r for _, r in positions.values()) + 1
        occupied = set(positions.values())
        size = self.slider_size.value()
        for t in self.experiment.tiles:
            c, r = positions[t.stack]
            btn = _TileButton()
            btn.setCheckable(True)
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            text = t.stack + ("  ★ centre" if t.stack == self.centre.stack else "")
            btn.setText(text)
            btn.setToolTip(self._tile_tooltip(t))
            btn.setIconSize(QSize(size, size))
            btn.clicked.connect(lambda _=False, s=t.stack: self._select(s))
            btn.double_clicked.connect(lambda s=t.stack: (self._select(s), self.accept()))
            grid.addWidget(btn, r, c)
            self._buttons[t.stack] = btn
        for r in range(rows):
            for c in range(cols):
                if (c, r) not in occupied:
                    spacer = QLabel()
                    spacer.setFixedSize(size, size)
                    grid.addWidget(spacer, r, c)
        self._scroll.setWidget(container)
        self._style_buttons()
        self._start_loading()
        self._select(self.selected_tile.stack if self.selected_tile else self.centre.stack)

    def _tile_tooltip(self, t: RawTile) -> str:
        lines = [f"Stack {t.stack}", f"obj {t.objective} / cam {t.camera}"]
        if t.position_um:
            lines.append(f"Position (µm): {t.position_um[0]:.1f}, {t.position_um[1]:.1f}")
        files = t.channel_files(self.time_point)
        if not files:
            lines.append(f"No data at timepoint {self.time_point}")
        return "\n".join(lines)

    def _style_buttons(self) -> None:
        for stack, btn in self._buttons.items():
            sel = self.selected_tile is not None and stack == self.selected_tile.stack
            centre = stack == self.centre.stack
            border = "3px solid #4a90d9" if sel else ("2px dashed #e0a030" if centre else "1px solid #444")
            btn.setStyleSheet(f"QToolButton {{ border: {border}; padding: 2px; }}")
            btn.setChecked(sel)
            has_data = bool(self.experiment.tile(stack).channel_files(self.time_point))
            btn.setEnabled(has_data)

    def _start_loading(self) -> None:
        if self._loader is not None:
            self._loader.stop()
            self._loader.wait()
        view = self._view()
        jobs = []
        # Selected tile first so the preview appears quickly.
        order = sorted(
            self.experiment.tiles,
            key=lambda t: 0 if self.selected_tile and t.stack == self.selected_tile.stack else 1,
        )
        for t in order:
            jobs.append((t.stack, t.channel_files(self.time_point)))
        self._pending = {s for s, _ in jobs}
        self._update_status()
        self._loader = _ThumbnailLoader(jobs, view, self._cache)
        self._loader.tile_ready.connect(self._on_tile_ready)
        self._loader.start()

    def _update_status(self) -> None:
        n = len(self.experiment.tiles)
        left = len(self._pending)
        if left:
            self.lbl_status.setText(f"Loading MIP previews… {n - left}/{n}")
        else:
            self.lbl_status.setText(
                f"{n} tiles. Click to select, double-click to load. "
                "Dashed border = centre tile (the one headless mode uses)."
            )

    def _composite(self, t: RawTile, view: str) -> np.ndarray | None:
        files = {f.channel: f for f in t.channel_files(self.time_point)}
        images, colours = [], []
        for i, ch in enumerate(self._channels):
            if not self._chan_checks[i].isChecked() or ch not in files:
                continue
            images.append(self._cache.get((str(files[ch].path), view)))
            colours.append(channel_colour(i))
        return composite_rgb(images, colours, gain=self.slider_gain.value() / 100.0)

    def _on_tile_ready(self, stack: str) -> None:
        self._pending.discard(stack)
        self._update_status()
        self._refresh_tile(stack)

    def _refresh_tile(self, stack: str) -> None:
        btn = self._buttons.get(stack)
        if btn is None:
            return
        rgb = self._composite(self.experiment.tile(stack), self._view())
        if rgb is not None:
            btn.setIcon(QIcon(_rgb_to_pixmap(rgb)))
        if self.selected_tile is not None and stack == self.selected_tile.stack:
            self._refresh_preview()

    def _refresh_all(self, *_: Any) -> None:
        for stack in self._buttons:
            self._refresh_tile(stack)
        self._refresh_preview()

    def _refresh_preview(self) -> None:
        t = self.selected_tile
        if t is None:
            self.lbl_preview.clear()
            self.lbl_selected.setText("No tile selected.")
            return
        rgb = self._composite(t, self._view())
        if rgb is not None:
            pm = _rgb_to_pixmap(rgb).scaled(
                self.lbl_preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.lbl_preview.setPixmap(pm)
        else:
            self.lbl_preview.setText("No MIP preview available")
        files = t.channel_files(self.time_point)
        chans = ", ".join(f.label for f in files) or "none"
        centre = " (centre tile)" if t.stack == self.centre.stack else ""
        self.lbl_selected.setText(
            f"<b>{t.stack}</b>{centre}<br>Timepoint {self.time_point:05d}<br>Channels: {chans}"
        )

    # ---- events ---------------------------------------------------------- #

    def _select(self, stack: str) -> None:
        self.selected_tile = self.experiment.tile(stack)
        self._style_buttons()
        self._refresh_preview()
        self.btn_load.setEnabled(bool(self.selected_tile.channel_files(self.time_point)))

    def _on_tp_changed(self, _index: int) -> None:
        self.time_point = self.combo_tp.currentData()
        self._style_buttons()
        for b in self._buttons.values():
            b.setIcon(QIcon())
        self._start_loading()
        self._select(self.selected_tile.stack if self.selected_tile else self.centre.stack)

    def _on_view_changed(self, _index: int) -> None:
        for b in self._buttons.values():
            b.setIcon(QIcon())
        self._start_loading()
        self._refresh_preview()

    def _on_size_changed(self, value: int) -> None:
        for b in self._buttons.values():
            b.setIconSize(QSize(value, value))

    def done(self, result: int) -> None:  # noqa: D401 - Qt override
        if self._loader is not None:
            self._loader.stop()
            self._loader.wait()
        super().done(result)
