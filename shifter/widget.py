"""Main docked widget (Qt-based panel) for the Chromatic Shift Corrector."""

from __future__ import annotations

import logging
import os
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from qtpy.QtCore import QThread, Signal, Qt
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTableWidget,
    QToolButton,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QCheckBox,
    QDoubleSpinBox,
    QHeaderView,
    QAbstractItemView,
    QRadioButton,
    QButtonGroup,
    QInputDialog,
    QApplication,
    QDialog,
)

from shifter.data_loader import (
    BigTIFFLoader,
    H5Loader,
    scan_bigtiff_files,
    validate_channels,
    z_dimensions_summary,
)
from shifter.export_engine import (
    compute_chunk_size,
    estimate_output_sizes,
    run_export,
    run_export_h5,
)
from shifter.perf_logger import (
    setup_perf_log,
    timed_operation,
    log_event,
)
from shifter.memory import release_memory
from shifter.h5_utils import (
    H5FileManager,
    find_companion_header_files,
    scan_h5_files,
)
from shifter.mip_panel import (
    assemble_channel_panel,
    build_crosshair_overlay,
    compute_ortho_views,
)
from shifter.preview_engine import extract_subvolume, generate_preview
from shifter.progressive import ProgressiveDisplay
from shifter.headless import DEFAULT_ROI_Y, DEFAULT_SEARCH_XY, DEFAULT_SEARCH_Z
from shifter.registration_runner import register_channels
from shifter.landmarks import (
    LANDMARKS_FILENAME,
    build_landmarks,
    centre_voxel,
    channels_from_raw,
    landmark_position,
    log_record,
    write_landmarks,
    write_log,
)
from shifter.raw_scanner import RawExperiment, centre_tile, scan_raw_experiment
from shifter.shift_manager import ShiftManager
from shifter.utils import (
    DEFAULT_COLORMAPS,
    MAX_CHANNELS,
    h5_output_filename,
    parse_voxel_size_from_xml,
)
from shifter.registration import (
    ALGORITHM_REGISTRY,
    MAX_SEARCH_RANGE,
    CONFIDENCE_HIGH,
    CONFIDENCE_LOW,
    GUIDANCE_TEXT,
    RegistrationResult,
    confidence_color_rgb,
    estimate_registration_bytes,
    gpu_available,
    gpu_fail_reason,
    gpu_name,
    preprocess,
)

# Available napari colormaps for the dropdown.
COLORMAP_OPTIONS = [
    "magenta",
    "yellow",
    "cyan",
    "green",
    "red",
    "blue",
    "gray",
    "viridis",
    "inferno",
    "turbo",
]

logger = logging.getLogger(__name__)


class ExportWorker(QThread):
    """Background thread for full-volume export (BigTIFF or H5)."""

    # object (not int): byte counts for large exports can exceed the
    # ~2.1 GB range of a 32-bit Qt "int" signal argument.
    progress = Signal(object, object)  # (bytes_written, total_bytes)
    finished = Signal(str)  # metadata path or empty on cancel
    error = Signal(str)

    def __init__(
        self,
        loaders: list[Any],
        shift_manager: ShiftManager,
        output_dir: Path,
        ram_percent: int,
        voxel_xy: float,
        voxel_z: float,
        input_format: str = "bigtiff",
        roi: tuple[int, int, int, int, int, int] | None = None,
        write_pyramids: bool = True,
    ) -> None:
        super().__init__()
        self.loaders = loaders
        self.shift_manager = shift_manager
        self.output_dir = output_dir
        self.ram_percent = ram_percent
        self.voxel_xy = voxel_xy
        self.voxel_z = voxel_z
        self.input_format = input_format
        self.roi = roi
        self.write_pyramids = write_pyramids
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            setup_perf_log(self.output_dir)
            region_desc = "ROI" if self.roi else "full"
            log_event(f"Export started | format={self.input_format} "
                      f"channels={len(self.loaders)} ram%={self.ram_percent} "
                      f"region={region_desc}")
            with timed_operation("Full export (all channels)"):
                common_kwargs = dict(
                    progress_callback=lambda done, total: self.progress.emit(done, total),
                    cancel_check=lambda: self._cancelled,
                    voxel_xy=self.voxel_xy,
                    voxel_z=self.voxel_z,
                    roi=self.roi,
                )
                if self.input_format == "h5":
                    meta_path = run_export_h5(
                        self.loaders,
                        self.shift_manager,
                        self.output_dir,
                        self.ram_percent,
                        write_pyramids=self.write_pyramids,
                        **common_kwargs,
                    )
                else:
                    meta_path = run_export(
                        self.loaders,
                        self.shift_manager,
                        self.output_dir,
                        self.ram_percent,
                        **common_kwargs,
                    )
            # Hand the slab/pyramid working memory back to the OS now that the
            # export is done, so it isn't left pinned to the process afterward.
            release_memory(context="export")
            self.finished.emit(str(meta_path) if not self._cancelled else "")
        except MemoryError:
            log_event("Export aborted: out of memory")
            release_memory(context="export (after OOM)")
            self.error.emit(
                "Ran out of memory while exporting.\n\n"
                "The export streams the volume in Z-slabs sized to fit the "
                "selected RAM allocation, but the system had less free memory "
                "than expected — other applications, cached data, or the "
                "napari viewer itself all consume RAM that isn't available to "
                "the export.\n\n"
                "Try one of the following:\n"
                "  • Lower the RAM allocation slider before exporting "
                "(smaller slabs use less peak memory)\n"
                "  • Close other applications to free up RAM\n"
                "  • Export a smaller ROI instead of the full volume\n\n"
                "A performance_log.txt has been written to the output folder. "
                "Re-running with the CSC_DEBUG=1 environment variable set adds "
                "detailed per-slab memory and timing diagnostics to it."
            )
        except Exception:
            self.error.emit(traceback.format_exc())


class RegistrationWorker(QThread):
    """Background thread for auto-registration."""

    progress = Signal(int, int, str)  # (done, total, description)
    finished = Signal(list)  # list of (channel_index, RegistrationResult)
    error = Signal(str)

    def __init__(
        self,
        loaders: list[BigTIFFLoader],
        reference_index: int,
        channels_to_register: list[int],
        algorithm_name: str,
        algorithm_kwargs: dict,
        search_range_xy: int,
        search_range_z: int,
        roi_bounds: tuple[int, int, int, int],
        z_start: int,
        z_end: int,
        background_subtraction: bool,
        gaussian_smoothing: bool,
        use_gpu: bool,
        log_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.loaders = loaders
        self.reference_index = reference_index
        self.channels_to_register = channels_to_register
        self.algorithm_name = algorithm_name
        self.algorithm_kwargs = algorithm_kwargs
        self.search_range_xy = search_range_xy
        self.search_range_z = search_range_z
        self.roi_bounds = roi_bounds
        self.z_start = z_start
        self.z_end = z_end
        self.background_subtraction = background_subtraction
        self.gaussian_smoothing = gaussian_smoothing
        self.use_gpu = use_gpu
        self.log_dir = log_dir

    def run(self) -> None:
        # Route registration diagnostics to a performance_log.txt when we have a
        # directory to write it into; guarded so a read-only location never
        # breaks registration itself.
        if self.log_dir is not None:
            try:
                setup_perf_log(self.log_dir)
            except Exception:
                pass
        try:
            results = self._run_registration()
            # Registration allocates several float64 copies of the sub-volume;
            # once done they are unreferenced but the allocator hoards the pages,
            # which also shrinks the next export's RAM budget. Hand them back.
            release_memory(use_gpu=self.use_gpu, context="registration")
            self.finished.emit(results)
        except MemoryError:
            # Reclaim what we can so the app stays usable after an OOM.
            release_memory(use_gpu=self.use_gpu, context="registration (after OOM)")
            self.error.emit(
                "Ran out of memory while registering this sub-volume. "
                "Large ROIs and Z ranges require several full-precision "
                "copies of the data in RAM at once for FFT-based algorithms.\n\n"
                "Try shrinking the ROI rectangle or the Z range, closing "
                "other applications to free up RAM, or switching to a "
                "smaller search range."
            )
        except Exception:
            self.error.emit(traceback.format_exc())

    def _run_registration(self) -> list:
        return register_channels(
            self.loaders,
            self.reference_index,
            self.channels_to_register,
            self.algorithm_name,
            self.algorithm_kwargs,
            self.search_range_xy,
            self.search_range_z,
            self.roi_bounds,
            self.z_start,
            self.z_end,
            self.background_subtraction,
            self.gaussian_smoothing,
            self.use_gpu,
            progress=self.progress.emit,
        )


def _deformable_output_name(filename: str) -> str:
    """Output filename for a deformably-corrected channel — always ``.tif``.

    Strips a known input extension (``.lux.h5``, ``.h5``, ``.tiff``, ``.tif``) and
    appends ``_deformable_roi.tif``, since the deformable path writes BigTIFF
    regardless of the input format.
    """
    base = filename
    for ext in (".lux.h5", ".h5", ".tiff", ".tif"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
            break
    return f"{base}_deformable_roi.tif"


class DeformableExportWorker(QThread):
    """Background thread for deformable (deedsBCV) ROI export.

    Entirely separate from the integer ``RegistrationWorker``/``ExportWorker``
    path: it solves a dense displacement field per selected channel, warps the
    raw ROI sub-volume with sub-voxel interpolation, and writes the corrected
    volumes to BigTIFF. It never touches ``ShiftManager`` or the integer export.
    """

    progress = Signal(int, int, str)  # (done, total, description) scaled by 100
    finished = Signal(str)  # output directory
    error = Signal(str)

    def __init__(
        self,
        loaders: list[Any],
        reference_index: int,
        channels_to_register: list[int],
        roi_bounds: tuple[int, int, int, int],
        z_start: int,
        z_end: int,
        background_subtraction: bool,
        gaussian_smoothing: bool,
        use_gpu: bool,
        output_dir: Path,
        output_names: dict[int, str],
    ) -> None:
        super().__init__()
        self.loaders = loaders
        self.reference_index = reference_index
        self.channels_to_register = channels_to_register
        self.roi_bounds = roi_bounds
        self.z_start = z_start
        self.z_end = z_end
        self.background_subtraction = background_subtraction
        self.gaussian_smoothing = gaussian_smoothing
        self.use_gpu = use_gpu
        self.output_dir = output_dir
        self.output_names = output_names

    def run(self) -> None:
        try:
            self._export()
            release_memory(use_gpu=self.use_gpu, context="deformable export")
            self.finished.emit(str(self.output_dir))
        except Exception:
            release_memory(use_gpu=self.use_gpu, context="deformable export (error)")
            self.error.emit(traceback.format_exc())

    def _export(self) -> None:
        from shifter.registration.deeds_deformable import (
            register_deformable,
            warp_corrected,
        )
        from shifter.export_engine import write_volume_tiff

        y0, y1, x0, x1 = self.roi_bounds
        scale = 100

        def sub(ch_i):
            return extract_subvolume(
                self.loaders[ch_i].dask_array,
                self.z_start, self.z_end, y0, y1, x0, x1,
            )

        ref_raw = sub(self.reference_index)
        ref_pp = preprocess(
            ref_raw,
            background_subtraction=self.background_subtraction,
            gaussian_smoothing=self.gaussian_smoothing,
            use_gpu=self.use_gpu,
        )

        # Every channel is written: reference and unselected channels verbatim,
        # selected channels deformably corrected.
        all_channels = list(range(len(self.loaders)))
        total = len(all_channels)

        for done, ch_i in enumerate(all_channels):
            name = self.output_names[ch_i]
            out_path = self.output_dir / name

            if ch_i == self.reference_index or ch_i not in self.channels_to_register:
                self.progress.emit(done * scale, total * scale, f"Writing channel {ch_i}...")
                write_volume_tiff(sub(ch_i), out_path)
                continue

            self.progress.emit(
                done * scale, total * scale, f"Deformable registration channel {ch_i}..."
            )
            mov_raw = sub(ch_i)
            mov_pp = preprocess(
                mov_raw,
                background_subtraction=self.background_subtraction,
                gaussian_smoothing=self.gaussian_smoothing,
                use_gpu=self.use_gpu,
            )
            result = register_deformable(
                ref_pp, mov_pp, use_gpu=self.use_gpu,
                progress_callback=lambda f, d=done: self.progress.emit(
                    int((d + f) * scale), total * scale,
                    f"Deformable registration channel {ch_i}...",
                ),
            )
            corrected = warp_corrected(mov_raw, result, use_gpu=self.use_gpu)
            write_volume_tiff(corrected, out_path)

        self.progress.emit(total * scale, total * scale, "Deformable export complete.")


class DeformablePreviewWorker(QThread):
    """Background thread that deformably corrects the ROI for in-viewer preview.

    Solves the dense field per selected channel and warps the raw ROI sub-volume,
    but writes nothing — it returns the corrected sub-volumes so the widget can
    add them as napari layers for visual QC before a full deformable export.
    """

    progress = Signal(int, int, str)  # (done, total, description) scaled by 100
    # Emits (layers, translate): layers is a list of (name, ndarray, colormap);
    # translate is the (z, y, x) ROI origin.
    finished = Signal(object)
    error = Signal(str)

    def __init__(
        self,
        loaders: list[Any],
        reference_index: int,
        channels_to_register: list[int],
        roi_bounds: tuple[int, int, int, int],
        z_start: int,
        z_end: int,
        background_subtraction: bool,
        gaussian_smoothing: bool,
        use_gpu: bool,
        colormaps: dict[int, str],
        filenames: dict[int, str],
    ) -> None:
        super().__init__()
        self.loaders = loaders
        self.reference_index = reference_index
        self.channels_to_register = channels_to_register
        self.roi_bounds = roi_bounds
        self.z_start = z_start
        self.z_end = z_end
        self.background_subtraction = background_subtraction
        self.gaussian_smoothing = gaussian_smoothing
        self.use_gpu = use_gpu
        self.colormaps = colormaps
        self.filenames = filenames

    def run(self) -> None:
        try:
            payload = self._compute()
            release_memory(use_gpu=self.use_gpu, context="deformable preview")
            self.finished.emit(payload)
        except Exception:
            release_memory(use_gpu=self.use_gpu, context="deformable preview (error)")
            self.error.emit(traceback.format_exc())

    def _compute(self):
        from shifter.registration.deeds_deformable import (
            register_deformable,
            warp_corrected,
        )

        y0, y1, x0, x1 = self.roi_bounds
        scale = 100

        def sub(ch_i):
            return extract_subvolume(
                self.loaders[ch_i].dask_array,
                self.z_start, self.z_end, y0, y1, x0, x1,
            )

        ref_raw = sub(self.reference_index)
        ref_pp = preprocess(
            ref_raw,
            background_subtraction=self.background_subtraction,
            gaussian_smoothing=self.gaussian_smoothing,
            use_gpu=self.use_gpu,
        )

        # The reference channel (uncorrected) is shown for comparison.
        layers = [
            (
                f"{self.filenames[self.reference_index]}_deformable_ref",
                ref_raw,
                self.colormaps.get(self.reference_index, "gray"),
            )
        ]

        total = len(self.channels_to_register) + 1
        for done, ch_i in enumerate(self.channels_to_register, start=1):
            self.progress.emit(
                done * scale, total * scale,
                f"Deformable preview channel {ch_i}...",
            )
            mov_raw = sub(ch_i)
            mov_pp = preprocess(
                mov_raw,
                background_subtraction=self.background_subtraction,
                gaussian_smoothing=self.gaussian_smoothing,
                use_gpu=self.use_gpu,
            )
            result = register_deformable(
                ref_pp, mov_pp, use_gpu=self.use_gpu,
                progress_callback=lambda f, d=done: self.progress.emit(
                    int((d - 1 + f) * scale), total * scale,
                    f"Deformable preview channel {ch_i}...",
                ),
            )
            corrected = warp_corrected(mov_raw, result, use_gpu=self.use_gpu)
            layers.append(
                (
                    f"{self.filenames[ch_i]}_deformable_preview",
                    corrected,
                    self.colormaps.get(ch_i, DEFAULT_COLORMAPS[0]),
                )
            )

        self.progress.emit(total * scale, total * scale, "Deformable preview complete.")
        return layers, (self.z_start, y0, x0)


class ChromaticShiftWidget(QWidget):
    """Docked widget providing the full chromatic-shift-correction workflow."""

    def __init__(self, napari_viewer: Any) -> None:
        super().__init__()
        self.viewer = napari_viewer
        self.shift_manager = ShiftManager()
        self.loaders: list[Any] = []  # BigTIFFLoader or H5Loader
        self._preview_layer_names: list[str] = []
        self._shapes_layer = None
        self._export_worker: ExportWorker | None = None
        self._registration_worker: RegistrationWorker | None = None
        self._deformable_worker: DeformableExportWorker | None = None
        self._deformable_preview_worker: DeformablePreviewWorker | None = None

        # Per-channel confidence scores (channel_index -> confidence float).
        self._confidence_scores: dict[int, float] = {}

        # Workflow mode: "fused" (register + rewrite data) or "raw" (register one
        # raw tile + write landmarks.lmvx.json for the Luxendo Image Processor).
        self._mode: str = "fused"
        self._raw_experiment: RawExperiment | None = None
        self._raw_tile_stack: str | None = None
        self._raw_files_by_path: dict[str, Any] = {}
        self._raw_loaded_files: list[Any] = []  # RawChannelFile per loader
        self._raw_wavelength_override: dict[int, str] = {}

        # Format state: "bigtiff" or "h5".
        self._input_format: str = "h5"
        self._h5_file_manager: H5FileManager | None = None

        # Pyramid level range for viewer (0 = full-res, higher = more downsampled).
        self._pyramid_min_level: int = 0
        self._pyramid_max_level: int | None = None

        # MIP panel state.
        self._raw_subvolumes: list[np.ndarray] = []
        self._mip_channel_layer_names: list[str] = []
        self._mip_crosshair_name: str = "MIP Crosshairs"
        self._mip_sub_dims: tuple[int, int, int] | None = None  # (nz, ny, nx)
        # Shifted preview volumes and the sub-volume Z their XY panel shows.
        self._shifted_subvolumes: list[np.ndarray] = []
        self._mip_xy_z: int | None = None
        self._mip_gap: int = 2
        self._mip_translate: tuple[int, int] = (0, 0)
        self._preview_z_start: int = 0
        self._suppress_mip_update: bool = False
        self._dims_connected: bool = False

        # Low-res-first navigation for the multiscale channel layers.
        self._progressive = ProgressiveDisplay(self.viewer)

        self._build_ui()

    # ------------------------------------------------------------------ #
    # UI Construction
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        outer = QVBoxLayout()
        outer.setContentsMargins(4, 4, 4, 4)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(self._build_mode_section())
        layout.addWidget(self._build_data_section())
        layout.addWidget(self._build_shift_section())
        layout.addWidget(self._build_registration_section())
        layout.addWidget(self._build_preview_section())
        self._export_group = self._build_export_section()
        layout.addWidget(self._export_group)
        self._landmarks_group = self._build_landmarks_section()
        layout.addWidget(self._landmarks_group)
        self._apply_mode_visibility()

        layout.addStretch()
        container.setLayout(layout)
        scroll.setWidget(container)
        outer.addWidget(scroll)
        self.setLayout(outer)

    # ---- Mode Section -------------------------------------------------- #

    def _build_mode_section(self) -> QGroupBox:
        grp = QGroupBox("Mode")
        lay = QVBoxLayout()
        self.combo_mode = QComboBox()
        self.combo_mode.addItem("Fused dataset → write shifted data", "fused")
        self.combo_mode.addItem("Raw data → write landmarks file", "raw")
        self.combo_mode.setToolTip(
            "Fused: register channels of a registered/fused dataset and write "
            "corrected copies.\nRaw: pick one tile of a raw Luxendo acquisition, "
            "register its channels and write landmarks.lmvx.json for the "
            "Image Processor's landmarks registration."
        )
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        lay.addWidget(self.combo_mode)
        grp.setLayout(lay)
        return grp

    # ---- Data Loading Section ---------------------------------------- #

    def _build_data_section(self) -> QGroupBox:
        grp = QGroupBox("Data Loading")
        lay = QVBoxLayout()

        # Fused-mode source controls (format + directory).
        self._fused_source_widget = QWidget()
        fused_lay = QVBoxLayout()
        fused_lay.setContentsMargins(0, 0, 0, 0)
        self._fused_source_widget.setLayout(fused_lay)

        # Format selector
        row_format = QHBoxLayout()
        row_format.addWidget(QLabel("Format:"))
        self.combo_format = QComboBox()
        self.combo_format.addItems(["BigTIFF (.tif)", "Luxendo H5 (.lux.h5)"])
        self.combo_format.setCurrentIndex(1)
        self.combo_format.currentIndexChanged.connect(self._on_format_changed)
        row_format.addWidget(self.combo_format)
        fused_lay.addLayout(row_format)

        # Directory selector
        row_dir = QHBoxLayout()
        self.btn_select_dir = QPushButton("Select Directory")
        self.btn_select_dir.clicked.connect(self._on_select_directory)
        self.lbl_dir = QLineEdit()
        self.lbl_dir.setReadOnly(True)
        self.lbl_dir.setPlaceholderText("No directory selected")
        row_dir.addWidget(self.btn_select_dir)
        row_dir.addWidget(self.lbl_dir)
        fused_lay.addLayout(row_dir)
        lay.addWidget(self._fused_source_widget)

        # Raw-mode source controls (experiment folder, timepoint, tile).
        self._raw_source_widget = self._build_raw_source_widget()
        lay.addWidget(self._raw_source_widget)

        # File table: checkbox | filename | channel order | reference radio | colormap
        self.file_table = QTableWidget(0, 5)
        self.file_table.setHorizontalHeaderLabels(
            ["Include", "Filename", "Channel #", "Reference", "Colormap"]
        )
        self.file_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.Stretch
        )
        self.file_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.file_table.verticalHeader().setVisible(False)
        self.ref_button_group = QButtonGroup(self)
        lay.addWidget(self.file_table)

        # Voxel metadata
        row_voxel = QHBoxLayout()
        row_voxel.addWidget(QLabel("XY pixel (µm):"))
        self.spin_voxel_xy = QDoubleSpinBox()
        self.spin_voxel_xy.setDecimals(4)
        self.spin_voxel_xy.setRange(0.0001, 100.0)
        self.spin_voxel_xy.setValue(0.3)
        row_voxel.addWidget(self.spin_voxel_xy)
        row_voxel.addWidget(QLabel("Z step (µm):"))
        self.spin_voxel_z = QDoubleSpinBox()
        self.spin_voxel_z.setDecimals(4)
        self.spin_voxel_z.setRange(0.0001, 100.0)
        self.spin_voxel_z.setValue(1.0)
        row_voxel.addWidget(self.spin_voxel_z)
        lay.addLayout(row_voxel)

        # Voxel source label (shown for H5 when auto-filled from metadata).
        self.lbl_voxel_source = QLabel("")
        self.lbl_voxel_source.setStyleSheet("color: #888; font-size: 11px;")
        self.lbl_voxel_source.setVisible(False)
        lay.addWidget(self.lbl_voxel_source)

        # Load button
        self.btn_load = QPushButton("Load Data")
        self.btn_load.clicked.connect(self._on_load_data)
        lay.addWidget(self.btn_load)

        # -- Pyramid level range controls -------------------------------- #
        self.lbl_pyramid_info = QLabel("No pyramid data loaded.")
        self.lbl_pyramid_info.setStyleSheet("color: #888; font-size: 11px;")
        self.lbl_pyramid_info.setWordWrap(True)
        lay.addWidget(self.lbl_pyramid_info)

        row_pyr_min = QHBoxLayout()
        row_pyr_min.addWidget(QLabel("Finest level:"))
        self.spin_pyramid_min = QSpinBox()
        self.spin_pyramid_min.setMinimum(0)
        self.spin_pyramid_min.setMaximum(0)
        self.spin_pyramid_min.setValue(0)
        self.spin_pyramid_min.setToolTip(
            "Highest resolution level (0 = full resolution)"
        )
        self.spin_pyramid_min.setEnabled(False)
        row_pyr_min.addWidget(self.spin_pyramid_min)
        lay.addLayout(row_pyr_min)

        row_pyr_max = QHBoxLayout()
        row_pyr_max.addWidget(QLabel("Coarsest level:"))
        self.spin_pyramid_max = QSpinBox()
        self.spin_pyramid_max.setMinimum(0)
        self.spin_pyramid_max.setMaximum(0)
        self.spin_pyramid_max.setValue(0)
        self.spin_pyramid_max.setToolTip(
            "Lowest resolution level (highest downsample factor)"
        )
        self.spin_pyramid_max.setEnabled(False)
        row_pyr_max.addWidget(self.spin_pyramid_max)
        lay.addLayout(row_pyr_max)

        self.btn_apply_pyramid = QPushButton("Apply Pyramid Range")
        self.btn_apply_pyramid.setEnabled(False)
        self.btn_apply_pyramid.clicked.connect(self._on_apply_pyramid_range)
        lay.addWidget(self.btn_apply_pyramid)

        # -- Navigation responsiveness ------------------------------------ #
        self.chk_lowres_nav = QCheckBox("Low resolution while zooming/panning/scrolling")
        self.chk_lowres_nav.setChecked(True)
        self.chk_lowres_nav.setToolTip(
            "Show a fast low-resolution copy (held in RAM) while you zoom, pan\n"
            "or scroll, and switch to full resolution shortly after you stop.\n"
            "Applies to pyramid (H5) data."
        )
        self.chk_lowres_nav.toggled.connect(self._on_lowres_nav_toggled)
        lay.addWidget(self.chk_lowres_nav)

        self.chk_async_render = QCheckBox("Load full resolution in the background")
        self.chk_async_render.setChecked(self._async_render_enabled())
        self.chk_async_render.setToolTip(
            "napari reads full-resolution tiles in a background thread, so the\n"
            "window stays responsive and the current (lower-resolution) image\n"
            "stays on screen until the sharper one is ready.\n"
            "Untick if you see rendering glitches."
        )
        self.chk_async_render.toggled.connect(self._on_async_render_toggled)
        lay.addWidget(self.chk_async_render)

        grp.setLayout(lay)
        return grp

    def _build_raw_source_widget(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout()
        lay.setContentsMargins(0, 0, 0, 0)

        row_dir = QHBoxLayout()
        self.btn_select_raw = QPushButton("Select Experiment Folder")
        self.btn_select_raw.setToolTip(
            "The timestamped experiment folder that holds the raw\\ and "
            "processed\\ folders (selecting the raw\\ folder itself also works)."
        )
        self.btn_select_raw.clicked.connect(self._on_select_raw_folder)
        self.lbl_raw_dir = QLineEdit()
        self.lbl_raw_dir.setReadOnly(True)
        self.lbl_raw_dir.setPlaceholderText("No experiment folder selected")
        row_dir.addWidget(self.btn_select_raw)
        row_dir.addWidget(self.lbl_raw_dir)
        lay.addLayout(row_dir)

        self.lbl_raw_summary = QLabel("")
        self.lbl_raw_summary.setWordWrap(True)
        self.lbl_raw_summary.setStyleSheet("color: #888; font-size: 11px;")
        lay.addWidget(self.lbl_raw_summary)

        row_tp = QHBoxLayout()
        row_tp.addWidget(QLabel("Reference timepoint:"))
        self.combo_raw_tp = QComboBox()
        self.combo_raw_tp.setToolTip(
            "Timepoint the shifts are measured on. The Image Processor applies "
            "the landmark registration of this timepoint to all timepoints."
        )
        self.combo_raw_tp.currentIndexChanged.connect(self._on_raw_tp_changed)
        row_tp.addWidget(self.combo_raw_tp)
        lay.addLayout(row_tp)

        row_tile = QHBoxLayout()
        self.btn_choose_tile = QPushButton("Choose Tile\u2026")
        self.btn_choose_tile.setEnabled(False)
        self.btn_choose_tile.clicked.connect(self._on_choose_tile)
        self.lbl_raw_tile = QLabel("No tile loaded")
        row_tile.addWidget(self.btn_choose_tile)
        row_tile.addWidget(self.lbl_raw_tile, stretch=1)
        lay.addLayout(row_tile)

        w.setLayout(lay)
        return w

    # ---- Landmarks Export Section (raw mode) -------------------------- #

    def _build_landmarks_section(self) -> QGroupBox:
        grp = QGroupBox("Landmarks Export")
        lay = QVBoxLayout()

        self.chk_lock_xy = QCheckBox("Lock X and Y (write the Z shift only)")
        self.chk_lock_xy.setChecked(True)
        self.chk_lock_xy.setToolTip(
            "Every channel's landmark gets exactly the reference's X and Y, so "
            "the Image Processor cannot add a lateral shift. While ticked, the "
            "XY search range is 0 and X/Y shifts stay 0."
        )
        self.chk_lock_xy.toggled.connect(self._on_lock_xy_toggled)
        lay.addWidget(self.chk_lock_xy)

        self.landmark_table = QTableWidget(0, 5)
        self.landmark_table.setHorizontalHeaderLabels(
            ["Channel", "Wavelength", "Shift X, Y, Z", "Landmark X, Y, Z", ""]
        )
        self.landmark_table.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.Stretch
        )
        self.landmark_table.setColumnHidden(4, True)
        self.landmark_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.landmark_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.landmark_table.verticalHeader().setVisible(False)
        lay.addWidget(self.landmark_table)

        self.lbl_landmarks_rule = QLabel(
            "Reference at the stack centre; other channels at centre \u2212 shift "
            "(raw-stack voxels, label LM_01)."
        )
        self.lbl_landmarks_rule.setWordWrap(True)
        self.lbl_landmarks_rule.setStyleSheet("color: #888; font-size: 11px;")
        lay.addWidget(self.lbl_landmarks_rule)

        self.lbl_landmarks_out = QLabel("Output: \u2014")
        self.lbl_landmarks_out.setWordWrap(True)
        lay.addWidget(self.lbl_landmarks_out)

        self.btn_write_landmarks = QPushButton(f"Write {LANDMARKS_FILENAME}")
        self.btn_write_landmarks.setEnabled(False)
        self.btn_write_landmarks.clicked.connect(self._on_write_landmarks)
        lay.addWidget(self.btn_write_landmarks)

        hint = QLabel(
            "In the Image Processor: Registration \u2192 Landmarks registration ON; "
            "keep \u2018Use registration of reference time point for all time "
            "points\u2019 ON."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888; font-size: 11px;")
        lay.addWidget(hint)

        grp.setLayout(lay)
        return grp

    # ---- Shift Specification Section --------------------------------- #

    def _build_shift_section(self) -> QGroupBox:
        grp = QGroupBox("Shift Specification")
        lay = QVBoxLayout()

        self.shift_table = QTableWidget(0, 6)
        self.shift_table.setHorizontalHeaderLabels(
            ["Channel", "Colormap", "X shift", "Y shift", "Z shift", "Confidence"]
        )
        self.shift_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch
        )
        self.shift_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.shift_table.verticalHeader().setVisible(False)
        lay.addWidget(self.shift_table)

        # Axis labels
        lay.addWidget(
            QLabel("Positive X = right, Positive Y = down, Positive Z = higher index")
        )

        self.chk_shift_main_view = QCheckBox("Show shifts in the main view")
        self.chk_shift_main_view.setChecked(True)
        self.chk_shift_main_view.setToolTip(
            "Offset each channel layer by its shift so the main XY view shows\n"
            "the corrected alignment as you edit shifts. This only moves the\n"
            "layers on screen (no data is recomputed); untick to see the\n"
            "uncorrected data."
        )
        self.chk_shift_main_view.toggled.connect(lambda _c: self._apply_shift_offsets())
        lay.addWidget(self.chk_shift_main_view)

        # Confidence guidance text
        self.lbl_confidence_guide = QLabel(GUIDANCE_TEXT)
        self.lbl_confidence_guide.setWordWrap(True)
        self.lbl_confidence_guide.setStyleSheet("color: #888; font-size: 11px;")
        self.lbl_confidence_guide.setVisible(False)
        lay.addWidget(self.lbl_confidence_guide)

        self.btn_reset_shifts = QPushButton("Reset All Shifts")
        self.btn_reset_shifts.clicked.connect(self._on_reset_shifts)
        lay.addWidget(self.btn_reset_shifts)

        grp.setLayout(lay)
        return grp

    # ---- Auto-Registration Section ----------------------------------- #

    def _build_registration_section(self) -> QGroupBox:
        grp = QGroupBox("Auto-Registration")
        lay = QVBoxLayout()

        # Algorithm selector.
        row_algo = QHBoxLayout()
        row_algo.addWidget(QLabel("Algorithm:"))
        self.combo_algorithm = QComboBox()
        self.combo_algorithm.addItems(list(ALGORITHM_REGISTRY.keys()))
        self.combo_algorithm.currentTextChanged.connect(self._on_algorithm_changed)
        row_algo.addWidget(self.combo_algorithm)
        lay.addLayout(row_algo)

        # Algorithm-specific options container.
        self._algo_options_container = QWidget()
        self._algo_options_layout = QVBoxLayout()
        self._algo_options_layout.setContentsMargins(0, 0, 0, 0)

        # Phase correlation normalization option.
        row_norm = QHBoxLayout()
        row_norm.addWidget(QLabel("Normalization:"))
        self.combo_normalization = QComboBox()
        self.combo_normalization.addItems(["Phase", "None"])
        row_norm.addWidget(self.combo_normalization)
        self._phase_norm_widget = QWidget()
        self._phase_norm_widget.setLayout(row_norm)
        self._algo_options_layout.addWidget(self._phase_norm_widget)

        self._algo_options_container.setLayout(self._algo_options_layout)
        lay.addWidget(self._algo_options_container)

        # Default to Mutual Information. Set after the options container exists so
        # the currentTextChanged handler can toggle option visibility safely.
        self.combo_algorithm.setCurrentText("Mutual Information")

        # Channel selection.
        lay.addWidget(QLabel("Channels to register:"))
        self._reg_channel_checkboxes: list[tuple[int, QCheckBox]] = []
        self._reg_channels_container = QWidget()
        self._reg_channels_layout = QVBoxLayout()
        self._reg_channels_layout.setContentsMargins(0, 0, 0, 0)
        self._reg_channels_container.setLayout(self._reg_channels_layout)
        lay.addWidget(self._reg_channels_container)

        # Search range.
        row_sr_xy = QHBoxLayout()
        row_sr_xy.addWidget(QLabel("XY search range (voxels):"))
        self.spin_sr_xy = QSpinBox()
        self.spin_sr_xy.setRange(0, MAX_SEARCH_RANGE)
        self.spin_sr_xy.setToolTip("0 = no XY search: only the Z shift is registered.")
        self.spin_sr_xy.setValue(DEFAULT_SEARCH_XY)
        row_sr_xy.addWidget(self.spin_sr_xy)
        lay.addLayout(row_sr_xy)

        row_sr_z = QHBoxLayout()
        row_sr_z.addWidget(QLabel("Z search range (voxels):"))
        self.spin_sr_z = QSpinBox()
        self.spin_sr_z.setRange(1, MAX_SEARCH_RANGE)
        self.spin_sr_z.setValue(DEFAULT_SEARCH_Z)
        row_sr_z.addWidget(self.spin_sr_z)
        lay.addLayout(row_sr_z)

        # Preprocessing toggles.
        self.chk_bg_sub = QCheckBox("Background subtraction (percentile-based)")
        self.chk_bg_sub.setChecked(False)
        lay.addWidget(self.chk_bg_sub)

        self.chk_gaussian = QCheckBox("Gaussian smoothing (\u03c3 = 2, 2, 1)")
        self.chk_gaussian.setChecked(False)
        lay.addWidget(self.chk_gaussian)

        # GPU indicator.
        self.lbl_gpu_status = QLabel()
        self._update_gpu_indicator()
        lay.addWidget(self.lbl_gpu_status)

        # Registration ROI: a thin slab through the middle of the volume.
        self.btn_add_reg_roi = QPushButton("Add registration ROI")
        self.btn_add_reg_roi.clicked.connect(self._on_add_registration_roi)
        self.btn_add_reg_roi.setEnabled(False)
        self.btn_add_reg_roi.setToolTip("Load a dataset first.")
        lay.addWidget(self.btn_add_reg_roi)

        self.btn_reg_roi_size = QToolButton()
        self.btn_reg_roi_size.setText("Registration ROI size")
        self.btn_reg_roi_size.setCheckable(True)
        self.btn_reg_roi_size.setChecked(False)
        self.btn_reg_roi_size.setArrowType(Qt.RightArrow)
        self.btn_reg_roi_size.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.btn_reg_roi_size.setStyleSheet("QToolButton { border: none; }")
        self.btn_reg_roi_size.toggled.connect(self._on_toggle_reg_roi_size)
        lay.addWidget(self.btn_reg_roi_size)

        # Sizes are centred on the volume; X and Z default to the full
        # extent once a dataset is loaded.
        self._reg_roi_size_container = QWidget()
        size_lay = QVBoxLayout()
        size_lay.setContentsMargins(12, 0, 0, 0)
        self.spin_reg_roi_x = QSpinBox()
        self.spin_reg_roi_y = QSpinBox()
        self.spin_reg_roi_z = QSpinBox()
        for label, spin in [
            ("X size (voxels):", self.spin_reg_roi_x),
            ("Y size (voxels):", self.spin_reg_roi_y),
            ("Z size (planes):", self.spin_reg_roi_z),
        ]:
            spin.setRange(1, 1_000_000)
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addWidget(spin)
            size_lay.addLayout(row)
        self.spin_reg_roi_x.setValue(1)
        self.spin_reg_roi_y.setValue(2)
        self.spin_reg_roi_z.setValue(1)
        self._reg_roi_size_container.setLayout(size_lay)
        self._reg_roi_size_container.setVisible(False)
        lay.addWidget(self._reg_roi_size_container)

        # Run button.
        self.btn_run_registration = QPushButton("Run Auto-Registration")
        self.btn_run_registration.clicked.connect(self._on_run_registration)
        self.btn_run_registration.setEnabled(False)
        self.btn_run_registration.setToolTip("Draw an ROI and specify Z range first.")
        lay.addWidget(self.btn_run_registration)

        # Progress.
        self.reg_progress_bar = QProgressBar()
        self.reg_progress_bar.setVisible(False)
        lay.addWidget(self.reg_progress_bar)

        self.lbl_reg_progress = QLabel("")
        self.lbl_reg_progress.setVisible(False)
        lay.addWidget(self.lbl_reg_progress)

        # Results summary.
        self.lbl_reg_result = QLabel("")
        self.lbl_reg_result.setWordWrap(True)
        self.lbl_reg_result.setVisible(False)
        lay.addWidget(self.lbl_reg_result)

        grp.setLayout(lay)
        return grp

    # ---- ROI Preview Section ----------------------------------------- #

    def _build_preview_section(self) -> QGroupBox:
        grp = QGroupBox("ROI Preview")
        lay = QVBoxLayout()

        self.btn_draw_roi = QPushButton("Draw ROI Rectangle")
        self.btn_draw_roi.clicked.connect(self._on_draw_roi)
        lay.addWidget(self.btn_draw_roi)

        row_z = QHBoxLayout()
        row_z.addWidget(QLabel("Z start:"))
        self.spin_z_start = QSpinBox()
        self.spin_z_start.setRange(0, 0)
        row_z.addWidget(self.spin_z_start)
        row_z.addWidget(QLabel("Z end:"))
        self.spin_z_end = QSpinBox()
        self.spin_z_end.setRange(0, 0)
        row_z.addWidget(self.spin_z_end)
        lay.addLayout(row_z)

        row_btns = QHBoxLayout()
        self.btn_load_preview = QPushButton("Load Preview")
        self.btn_load_preview.clicked.connect(self._on_load_preview)
        self.btn_clear_preview = QPushButton("Clear Preview")
        self.btn_clear_preview.clicked.connect(self._on_clear_preview)
        row_btns.addWidget(self.btn_load_preview)
        row_btns.addWidget(self.btn_clear_preview)
        lay.addLayout(row_btns)

        grp.setLayout(lay)
        return grp

    # ---- Export Section ----------------------------------------------- #

    def _build_export_section(self) -> QGroupBox:
        grp = QGroupBox("Export")
        lay = QVBoxLayout()

        # Output format indicator.
        self.lbl_output_format = QLabel("Output format: Luxendo H5 (.lux.h5)")
        self.lbl_output_format.setStyleSheet("font-weight: bold;")
        lay.addWidget(self.lbl_output_format)

        # Export region selector.
        row_region = QHBoxLayout()
        row_region.addWidget(QLabel("Export region:"))
        self.radio_export_full = QRadioButton("Full volume")
        self.radio_export_roi = QRadioButton("ROI only")
        self.radio_export_full.setChecked(True)
        self._export_region_group = QButtonGroup(self)
        self._export_region_group.addButton(self.radio_export_full, 0)
        self._export_region_group.addButton(self.radio_export_roi, 1)
        row_region.addWidget(self.radio_export_full)
        row_region.addWidget(self.radio_export_roi)
        lay.addLayout(row_region)

        row_outdir = QHBoxLayout()
        self.btn_select_outdir = QPushButton("Select Output Directory")
        self.btn_select_outdir.clicked.connect(self._on_select_output_dir)
        self.lbl_outdir = QLineEdit()
        self.lbl_outdir.setReadOnly(True)
        self.lbl_outdir.setPlaceholderText("No output directory selected")
        row_outdir.addWidget(self.btn_select_outdir)
        row_outdir.addWidget(self.lbl_outdir)
        lay.addLayout(row_outdir)

        row_ram = QHBoxLayout()
        row_ram.addWidget(QLabel("RAM allocation:"))
        self.slider_ram = QSlider(Qt.Horizontal)
        self.slider_ram.setRange(50, 95)
        self.slider_ram.setValue(90)
        self.slider_ram.setTickPosition(QSlider.TicksBelow)
        self.slider_ram.setTickInterval(5)
        self.lbl_ram = QLabel("90%")
        self.slider_ram.valueChanged.connect(
            lambda v: self.lbl_ram.setText(f"{v}%")
        )
        row_ram.addWidget(self.slider_ram)
        row_ram.addWidget(self.lbl_ram)
        lay.addLayout(row_ram)

        # Pyramids are built from each corrected slab in memory (no reread) and
        # the reduction is parallelised, so on a measured 431 GiB export they
        # cost ~7 min on top of a ~21 min pyramids-off floor. That is cheap
        # enough to write them by default: the multiscale layers give fast
        # zoomed-out viewing and keep the Imaris/BigDataViewer companion headers
        # matching the data without a single-resolution rewrite. Untick for the
        # fastest possible export when only full resolution is needed.
        self.chk_write_pyramids = QCheckBox(
            "Write low-resolution pyramid layers (H5 only)"
        )
        self.chk_write_pyramids.setChecked(True)
        lay.addWidget(self.chk_write_pyramids)

        self.btn_export = QPushButton("Apply && Export")
        self.btn_export.clicked.connect(self._on_export)
        lay.addWidget(self.btn_export)

        # Deformable (deedsBCV) ROI path — solves a dense sub-voxel displacement
        # field and warps the ROI, rather than applying a single integer shift.
        # "Preview" shows the corrected ROI as napari layers (nothing written);
        # "Export" writes corrected BigTIFF. Neither affects the shift table.
        self.btn_preview_deformable = QPushButton("Preview Deformable (deedsBCV, ROI)")
        self.btn_preview_deformable.setToolTip(
            "Deformably correct the drawn ROI for the registration-selected "
            "channels and show the result as napari layers (nothing is written)."
        )
        self.btn_preview_deformable.clicked.connect(self._on_preview_deformable)
        lay.addWidget(self.btn_preview_deformable)

        self.btn_export_deformable = QPushButton("Export Deformable (deedsBCV, ROI)")
        self.btn_export_deformable.setToolTip(
            "Dense sub-voxel deformable correction of the drawn ROI for the "
            "registration-selected channels. Writes corrected BigTIFF volumes."
        )
        self.btn_export_deformable.clicked.connect(self._on_export_deformable)
        lay.addWidget(self.btn_export_deformable)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        lay.addWidget(self.progress_bar)

        self.lbl_progress = QLabel("")
        self.lbl_progress.setVisible(False)
        lay.addWidget(self.lbl_progress)

        grp.setLayout(lay)
        return grp

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _update_gpu_indicator(self) -> None:
        """Update the GPU status label."""
        if gpu_available():
            name = gpu_name()
            self.lbl_gpu_status.setText(f"\u25cf GPU: {name}")
            self.lbl_gpu_status.setStyleSheet("color: #4a90d9; font-weight: bold;")
            self.lbl_gpu_status.setToolTip("")
        else:
            reason = gpu_fail_reason()
            self.lbl_gpu_status.setText("\u25cf CPU mode")
            self.lbl_gpu_status.setStyleSheet("color: #999; font-weight: bold;")
            if reason:
                self.lbl_gpu_status.setToolTip(reason)
            else:
                self.lbl_gpu_status.setToolTip(
                    "No compatible GPU detected. Install the CuPy wheel "
                    "matching your CUDA Toolkit (cupy-cuda12x for CUDA 12.x "
                    "or cupy-cuda13x for CUDA 13.x) for GPU acceleration."
                )

    def _on_algorithm_changed(self, text: str) -> None:
        """Show/hide algorithm-specific options."""
        self._phase_norm_widget.setVisible(text == "Phase Cross-Correlation")

    def _rebuild_registration_channels(self) -> None:
        """Rebuild the channel checkboxes in the auto-registration section."""
        # Clear existing.
        for _, chk in self._reg_channel_checkboxes:
            self._reg_channels_layout.removeWidget(chk)
            chk.deleteLater()
        self._reg_channel_checkboxes.clear()

        ref_idx = self.shift_manager.reference_index
        for i in range(len(self.shift_manager)):
            t = self.shift_manager[i]
            if t.is_reference:
                continue
            chk = QCheckBox(f"ch{i}: {t.filename}")
            chk.setChecked(True)
            self._reg_channels_layout.addWidget(chk)
            self._reg_channel_checkboxes.append((i, chk))

    def _has_roi(self) -> bool:
        """Check if an ROI rectangle has been drawn."""
        return (
            self._shapes_layer is not None
            and self._shapes_layer in self.viewer.layers
            and len(self._shapes_layer.data) > 0
        )

    def _update_run_button_state(self) -> None:
        """Enable the Run button only when ROI is defined and data loaded.

        Also enables the "Add registration ROI" button whenever data is loaded.
        """
        self.btn_add_reg_roi.setEnabled(bool(self.loaders))
        self.btn_add_reg_roi.setToolTip(
            "" if self.loaders else "Load a dataset first."
        )
        enabled = bool(self.loaders) and self._has_roi()
        self.btn_run_registration.setEnabled(enabled)
        if not enabled:
            self.btn_run_registration.setToolTip(
                "Draw an ROI and specify Z range first."
            )
        else:
            self.btn_run_registration.setToolTip("")

    def _on_format_changed(self, index: int) -> None:
        """Handle format dropdown change."""
        new_format = "h5" if index == 1 else "bigtiff"

        # If data is loaded and format is changing, confirm clear.
        if self.loaders and new_format != self._input_format:
            ans = QMessageBox.question(
                self,
                "Change Format",
                "Changing the format will unload all data. Continue?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                # Revert combo without triggering signal.
                self.combo_format.blockSignals(True)
                self.combo_format.setCurrentIndex(0 if self._input_format == "bigtiff" else 1)
                self.combo_format.blockSignals(False)
                return
            self._unload_all()
            self.lbl_dir.clear()

        self._input_format = new_format
        # Update format-dependent labels.
        if new_format == "h5":
            self.lbl_output_format.setText("Output format: Luxendo H5 (.lux.h5)")
        else:
            self.lbl_output_format.setText("Output format: BigTIFF")

    def _unload_all(self) -> None:
        """Unload all channels and clear the tables and channel layers."""
        self._close_loaders()
        self._on_clear_preview()
        self._progressive.detach()
        layers_to_remove = [l for l in self.viewer.layers if l.name.startswith("ch")]
        for l in layers_to_remove:
            self.viewer.layers.remove(l)
        self.file_table.setRowCount(0)
        self.shift_manager = ShiftManager()
        self._confidence_scores.clear()
        self._raw_loaded_files = []
        self._rebuild_shift_table()
        self._rebuild_registration_channels()

    # ------------------------------------------------------------------ #
    # Mode (fused / raw)
    # ------------------------------------------------------------------ #

    def _is_raw_mode(self) -> bool:
        return self._mode == "raw"

    def _xy_locked(self) -> bool:
        return self._is_raw_mode() and self.chk_lock_xy.isChecked()

    def _on_mode_changed(self, _index: int) -> None:
        new_mode = self.combo_mode.currentData() or "fused"
        if new_mode == self._mode:
            return
        if self.loaders:
            ans = QMessageBox.question(
                self,
                "Change Mode",
                "Changing the mode will unload all data. Continue?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                self.combo_mode.blockSignals(True)
                self.combo_mode.setCurrentIndex(0 if self._mode == "fused" else 1)
                self.combo_mode.blockSignals(False)
                return
            self._unload_all()
        else:
            self.file_table.setRowCount(0)

        self._mode = new_mode
        if new_mode == "raw":
            # Raw stacks are Luxendo H5.
            self.combo_format.blockSignals(True)
            self.combo_format.setCurrentIndex(1)
            self.combo_format.blockSignals(False)
            self._input_format = "h5"
            # Remember the fused-mode XY range to restore it when switching back.
            self._fused_xy_range = self.spin_sr_xy.value()
            self._xy_range_before_lock = self.spin_sr_xy.value()
        else:
            self.spin_sr_xy.setValue(getattr(self, "_fused_xy_range", DEFAULT_SEARCH_XY))
        self._apply_mode_visibility()
        self._apply_xy_lock_state()

    def _apply_mode_visibility(self) -> None:
        raw = self._is_raw_mode()
        self._fused_source_widget.setVisible(not raw)
        self._raw_source_widget.setVisible(raw)
        self._export_group.setVisible(not raw)
        self._landmarks_group.setVisible(raw)
        self.btn_load.setText("Reload Tile" if raw else "Load Data")
        self.btn_load.setToolTip(
            "Reload the tile's channels, e.g. after changing the reference channel."
            if raw else ""
        )

    def _apply_xy_lock_state(self) -> None:
        """Enforce the X/Y lock: XY search range 0 and X/Y shifts fixed at 0."""
        locked = self._xy_locked()
        if locked:
            if self.spin_sr_xy.value() != 0:
                self.spin_sr_xy.setValue(0)
            changed = False
            for i in range(len(self.shift_manager)):
                t = self.shift_manager[i]
                if t.shift_x or t.shift_y:
                    self.shift_manager.set_shift(i, "x", 0)
                    self.shift_manager.set_shift(i, "y", 0)
                    changed = True
            if changed:
                self._rebuild_shift_table()
        self.spin_sr_xy.setEnabled(not locked)
        self.spin_sr_xy.setToolTip(
            "Locked to 0 while 'Lock X and Y' is ticked (Landmarks Export)."
            if locked else "0 = no XY search: only the Z shift is registered."
        )
        for row in range(self.shift_table.rowCount()):
            if row >= len(self.shift_manager):
                break
            t = self.shift_manager[row]
            for col in (2, 3):
                spin = self.shift_table.cellWidget(row, col)
                if spin is not None:
                    spin.setEnabled(not t.is_reference and not locked)
        self._refresh_landmark_preview()

    def _on_lock_xy_toggled(self, checked: bool) -> None:
        if checked:
            self._xy_range_before_lock = self.spin_sr_xy.value()
        elif self.spin_sr_xy.value() == 0:
            prev = getattr(self, "_xy_range_before_lock", 0)
            self.spin_sr_xy.setValue(prev if prev > 0 else 3)
        self._apply_xy_lock_state()

    # ------------------------------------------------------------------ #
    # Raw data: experiment folder, timepoint, tile
    # ------------------------------------------------------------------ #

    def _on_select_raw_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Experiment Folder")
        if not path:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            exp = scan_raw_experiment(path)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Not a raw experiment", str(exc))
            return
        QApplication.restoreOverrideCursor()

        if self.loaders:
            self._unload_all()
        self._raw_experiment = exp
        self._raw_tile_stack = None
        self.lbl_raw_dir.setText(str(exp.root))
        summary = exp.summary()
        if exp.warnings:
            summary += "\n\u26a0 " + "\n\u26a0 ".join(exp.warnings[:5])
            if len(exp.warnings) > 5:
                summary += f"\n\u2026 and {len(exp.warnings) - 5} more"
        self.lbl_raw_summary.setText(summary)
        self.lbl_raw_tile.setText("No tile loaded")
        self.lbl_landmarks_out.setText(f"Output: {exp.root / LANDMARKS_FILENAME}")

        self.combo_raw_tp.blockSignals(True)
        self.combo_raw_tp.clear()
        for tp in exp.time_points:
            self.combo_raw_tp.addItem(f"{tp:05d}", tp)
        self.combo_raw_tp.setCurrentIndex(0)
        self.combo_raw_tp.blockSignals(False)
        self.btn_choose_tile.setEnabled(True)

        # Go straight on to picking a tile.
        self._on_choose_tile()

    def _raw_time_point(self) -> int | None:
        tp = self.combo_raw_tp.currentData()
        return None if tp is None else int(tp)

    def _on_choose_tile(self) -> None:
        exp = self._raw_experiment
        if exp is None:
            return
        from shifter.tile_picker import TilePickerDialog

        dlg = TilePickerDialog(
            exp,
            time_point=self._raw_time_point(),
            selected_stack=self._raw_tile_stack,
            parent=self,
        )
        if dlg.exec() != QDialog.Accepted or dlg.selected_tile is None:
            return
        # The picker has its own timepoint selector: keep the two in step.
        idx = self.combo_raw_tp.findData(dlg.time_point)
        if idx >= 0 and idx != self.combo_raw_tp.currentIndex():
            self.combo_raw_tp.blockSignals(True)
            self.combo_raw_tp.setCurrentIndex(idx)
            self.combo_raw_tp.blockSignals(False)
        self._raw_tile_stack = dlg.selected_tile.stack
        self._load_raw_tile()

    def _on_raw_tp_changed(self, _index: int) -> None:
        if self._raw_tile_stack is not None:
            self._load_raw_tile()

    def _load_raw_tile(self) -> None:
        """Fill the file table with the chosen tile's channels and load them."""
        exp = self._raw_experiment
        tp = self._raw_time_point()
        if exp is None or self._raw_tile_stack is None or tp is None:
            return
        tile = exp.tile(self._raw_tile_stack)
        files = tile.channel_files(tp)
        if not files:
            QMessageBox.warning(
                self, "No data",
                f"Tile {tile.stack} has no stacks at timepoint {tp:05d}.",
            )
            return
        if len(files) > MAX_CHANNELS:
            QMessageBox.warning(
                self, "Too many channels",
                f"Only the first {MAX_CHANNELS} of {len(files)} channels are loaded.",
            )
            files = files[:MAX_CHANNELS]

        from shifter.mosaic import stack_brightness

        brightness = [stack_brightness(f) for f in files]
        ref_row = 0
        if all(b is not None for b in brightness):
            ref_row = int(np.argmax(brightness))

        self._raw_files_by_path = {str(f.path): f for f in files}
        self._raw_wavelength_override = {}
        # Shown in the tables; layers become "ch0_561" etc.
        names = [f.wavelength or f"ch{f.channel}" for f in files]
        self._populate_file_table([f.path for f in files], display_names=names,
                                  reference_row=ref_row)

        vox = files[0].voxel_size_um
        if vox:
            self.spin_voxel_xy.setValue(vox[0])
            self.spin_voxel_z.setValue(vox[2])
            self.lbl_voxel_source.setText("from raw metadata JSON")
            self.lbl_voxel_source.setVisible(True)

        centre = " (centre tile)" if tile.stack == centre_tile(exp.tiles).stack else ""
        self.lbl_raw_tile.setText(f"Tile {tile.stack}{centre} \u00b7 timepoint {tp:05d}")
        self._on_load_data()

    # ------------------------------------------------------------------ #
    # Raw data: landmarks
    # ------------------------------------------------------------------ #

    def _landmark_centre(self) -> tuple[int, int, int] | None:
        ref = self.shift_manager.reference_index
        if not self.loaders or ref is None:
            return None
        return centre_voxel(tuple(self.loaders[ref].shape[:3]))

    def _refresh_landmark_preview(self) -> None:
        if not hasattr(self, "landmark_table"):
            return
        files = self._raw_loaded_files
        centre = self._landmark_centre()
        ready = (
            self._is_raw_mode()
            and bool(files)
            and centre is not None
            and len(files) == len(self.shift_manager)
        )
        self.btn_write_landmarks.setEnabled(ready)
        if not ready:
            self.landmark_table.setRowCount(0)
            return
        locked = self._xy_locked()
        self.landmark_table.setRowCount(len(files))
        for i, rf in enumerate(files):
            t = self.shift_manager[i]
            shift = (0, 0, 0) if t.is_reference else (t.shift_x, t.shift_y, t.shift_z)
            pos = landmark_position(centre, shift, lock_xy=locked)
            wl = self._raw_wavelength_override.get(i, rf.wavelength) or "?"
            ref = " (ref)" if t.is_reference else ""
            shown_shift = (0, 0, shift[2]) if locked else shift
            for col, text in enumerate([
                f"ch{rf.channel}{ref}",
                wl,
                ", ".join(f"{v:+d}" for v in shown_shift),
                ", ".join(str(v) for v in pos),
            ]):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.landmark_table.setItem(i, col, item)

    def _on_write_landmarks(self) -> None:
        exp = self._raw_experiment
        files = self._raw_loaded_files
        ref = self.shift_manager.reference_index
        centre = self._landmark_centre()
        tp = self._raw_time_point()
        if exp is None or not files or ref is None or centre is None or tp is None:
            QMessageBox.warning(self, "Nothing to write", "Load a tile first.")
            return

        # Every landmark needs its wavelength in "notes": ask for missing ones.
        for i, rf in enumerate(files):
            if self._raw_wavelength_override.get(i) or rf.wavelength:
                continue
            text, ok = QInputDialog.getText(
                self,
                "Wavelength missing",
                f"No wavelength was found in the metadata of channel {rf.channel}.\n"
                "Enter it (e.g. 488), or leave empty:",
            )
            if not ok:
                return
            self._raw_wavelength_override[i] = text.strip()

        path = exp.root / LANDMARKS_FILENAME
        if path.exists():
            ans = QMessageBox.question(
                self,
                "Replace landmarks?",
                f"{path} already exists.\n\nIt will be backed up (as "
                f"{LANDMARKS_FILENAME}.bak_<date_time>) and replaced. Continue?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return

        locked = self._xy_locked()
        shifts = {}
        for i in range(len(self.shift_manager)):
            t = self.shift_manager[i]
            shifts[i] = (t.shift_x, t.shift_y, t.shift_z)
        channels = channels_from_raw(files, shifts, ref, tp, self._raw_wavelength_override)
        doc = build_landmarks(channels, centre, lock_xy=locked, reference_time_point=tp)
        try:
            written, backup = write_landmarks(doc, exp.root)
            write_log(exp.root, log_record(
                experiment_root=exp.root,
                channels=channels,
                centre_xyz=centre,
                lock_xy=locked,
                reference_time_point=tp,
                landmarks_path=written,
                backup_path=backup,
                source="gui",
                registration={
                    "algorithm": self.combo_algorithm.currentText(),
                    "search_range_xy": self.spin_sr_xy.value(),
                    "search_range_z": self.spin_sr_z.value(),
                    "confidence": {
                        files[i].channel: c for i, c in self._confidence_scores.items()
                        if i < len(files)
                    },
                },
            ))
        except OSError as exc:
            QMessageBox.critical(self, "Write failed", f"Could not write landmarks:\n{exc}")
            return

        msg = f"Wrote {written}"
        if backup:
            msg += f"\n\nPrevious file backed up as {backup.name}"
        QMessageBox.information(self, "Landmarks written", msg)

    # ------------------------------------------------------------------ #
    # Callbacks — Data Loading
    # ------------------------------------------------------------------ #

    def _on_select_directory(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Data Directory")
        if not path:
            return
        self.lbl_dir.setText(path)
        dir_path = Path(path)

        if self._input_format == "h5":
            files = scan_h5_files(dir_path)
            self._populate_file_table(files)
            self.lbl_voxel_source.setVisible(False)
            # Try auto-filling voxel sizes from the first H5 file's metadata.
            if files:
                self._try_autofill_h5_voxel(files[0])
        else:
            files = scan_bigtiff_files(dir_path)
            self._populate_file_table(files)
            self.lbl_voxel_source.setVisible(False)
            # Auto-fill voxel sizes from XML metadata if available.
            voxel = parse_voxel_size_from_xml(dir_path)
            if voxel is not None:
                self.spin_voxel_xy.setValue(voxel[0])
                self.spin_voxel_z.setValue(voxel[1])

    def _try_autofill_h5_voxel(self, h5_path: Path) -> None:
        """Try to auto-fill voxel sizes from H5 metadata."""
        try:
            from shifter.h5_utils import parse_h5_metadata
            import h5py

            with h5py.File(str(h5_path), "r") as f:
                meta = parse_h5_metadata(f)
            xy = meta.get("voxel_size_xy_um")
            z = meta.get("voxel_size_z_um")
            if xy and xy > 0:
                self.spin_voxel_xy.setValue(xy)
            if z and z > 0:
                self.spin_voxel_z.setValue(z)
            if xy or z:
                self.lbl_voxel_source.setText("from H5 metadata")
                self.lbl_voxel_source.setVisible(True)
        except Exception:
            pass

    def _populate_file_table(
        self,
        files: list[Path],
        display_names: list[str] | None = None,
        reference_row: int = 0,
    ) -> None:
        # Clear existing radio buttons from group
        for btn in self.ref_button_group.buttons():
            self.ref_button_group.removeButton(btn)

        n = min(len(files), MAX_CHANNELS)
        self.file_table.setRowCount(n)
        for i in range(n):
            # Checkbox
            chk = QCheckBox()
            chk.setChecked(True)
            self.file_table.setCellWidget(i, 0, chk)

            # Filename (raw mode shows "ch0-561": every raw file is Cam_*_NNNNN.lux.h5)
            name = display_names[i] if display_names else files[i].name
            item = QTableWidgetItem(name)
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            item.setData(Qt.UserRole, str(files[i]))  # store full path
            item.setData(Qt.UserRole + 1, name)
            item.setToolTip(str(files[i]))
            self.file_table.setItem(i, 1, item)

            # Channel order
            spin = QSpinBox()
            spin.setRange(0, MAX_CHANNELS - 1)
            spin.setValue(i)
            self.file_table.setCellWidget(i, 2, spin)

            # Reference radio
            radio = QRadioButton()
            if i == reference_row:
                radio.setChecked(True)
            self.ref_button_group.addButton(radio, i)
            self.file_table.setCellWidget(i, 3, radio)

            # Colormap
            combo = QComboBox()
            combo.addItems(COLORMAP_OPTIONS)
            default_idx = i if i < len(DEFAULT_COLORMAPS) else 0
            try:
                combo.setCurrentIndex(COLORMAP_OPTIONS.index(DEFAULT_COLORMAPS[default_idx]))
            except (ValueError, IndexError):
                combo.setCurrentIndex(0)
            self.file_table.setCellWidget(i, 4, combo)

    def _on_load_data(self) -> None:
        # Close any previously loaded data.
        self._close_loaders()
        self._on_clear_preview()

        # Remove existing image layers.
        self._progressive.detach()
        layers_to_remove = [l for l in self.viewer.layers if l.name.startswith("ch")]
        for l in layers_to_remove:
            self.viewer.layers.remove(l)

        # Gather selected files in channel order.
        rows = self.file_table.rowCount()
        selected: list[tuple[int, Path, str]] = []  # (order, path, colormap)
        display_names: dict[Path, str] = {}
        ref_row = self.ref_button_group.checkedId()

        for i in range(rows):
            chk: QCheckBox = self.file_table.cellWidget(i, 0)
            if not chk.isChecked():
                continue
            order_spin: QSpinBox = self.file_table.cellWidget(i, 2)
            path = Path(self.file_table.item(i, 1).data(Qt.UserRole))
            display_names[path] = self.file_table.item(i, 1).data(Qt.UserRole + 1) or path.name
            cmap_combo: QComboBox = self.file_table.cellWidget(i, 4)
            selected.append((order_spin.value(), path, cmap_combo.currentText()))

        if not selected:
            QMessageBox.warning(self, "No files", "No files selected.")
            return

        selected.sort(key=lambda t: t[0])

        # Load files — format-specific.
        loaders: list[Any] = []
        filenames: list[str] = []
        colormaps: list[str] = []
        try:
            if self._input_format == "h5":
                self._h5_file_manager = H5FileManager()
                for _, path, cmap in selected:
                    loaders.append(H5Loader(path, self._h5_file_manager))
                    filenames.append(display_names.get(path, path.name))
                    colormaps.append(cmap)
                # Auto-fill voxel sizes from reference channel H5 metadata.
                ref_loader_idx = 0
                for idx, (_, path, _) in enumerate(selected):
                    for r in range(self.file_table.rowCount()):
                        item = self.file_table.item(r, 1)
                        if item and Path(item.data(Qt.UserRole)) == path:
                            if r == ref_row:
                                ref_loader_idx = idx
                            break
                ref_meta = loaders[ref_loader_idx].h5_metadata
                xy = ref_meta.get("voxel_size_xy_um")
                z = ref_meta.get("voxel_size_z_um")
                if xy and xy > 0:
                    self.spin_voxel_xy.setValue(xy)
                if z and z > 0:
                    self.spin_voxel_z.setValue(z)
                if xy or z:
                    self.lbl_voxel_source.setText("from H5 metadata")
                    self.lbl_voxel_source.setVisible(True)
            else:
                for _, path, cmap in selected:
                    loaders.append(BigTIFFLoader(path))
                    filenames.append(path.name)
                    colormaps.append(cmap)
                self.lbl_voxel_source.setVisible(False)
        except Exception as exc:
            QMessageBox.critical(self, "Load Error", str(exc))
            return

        # Validate.
        ok, msg = validate_channels(loaders)
        if not ok:
            QMessageBox.critical(self, "Validation Error", msg)
            for ld in loaders:
                ld.close()
            if self._h5_file_manager:
                self._h5_file_manager.close_all()
            return

        # Warn about mismatched Z.
        z_summary = z_dimensions_summary(loaders)
        z_vals = list(z_summary.values())
        if len(set(z_vals)) > 1:
            detail = "\n".join(f"  {k}: {v} planes" for k, v in z_summary.items())
            QMessageBox.warning(
                self,
                "Z Dimension Mismatch",
                f"Channels have different Z depths:\n{detail}\n\n"
                "The minimum Z will be used for shared operations.",
            )

        self.loaders = loaders

        # Determine reference index within the selected set.
        # ref_row is the row index in the file table; map to channel index.
        ref_channel = 0
        for idx, (order_val, path, _) in enumerate(selected):
            chk_row = None
            for r in range(self.file_table.rowCount()):
                item = self.file_table.item(r, 1)
                if item and Path(item.data(Qt.UserRole)) == path:
                    chk_row = r
                    break
            if chk_row == ref_row:
                ref_channel = idx
                break

        self.shift_manager.init_channels(filenames, ref_channel, colormaps)
        if self._is_raw_mode():
            self._raw_loaded_files = [
                self._raw_files_by_path[str(path)]
                for _, path, _ in selected
                if str(path) in self._raw_files_by_path
            ]
        else:
            self._raw_loaded_files = []

        # Configure pyramid range controls and add layers to napari.
        self._setup_pyramid_controls()
        self._reload_layers_with_pyramid_range()

        # Clear old confidence scores and update UI.
        self._confidence_scores.clear()
        self._rebuild_shift_table()
        self._rebuild_registration_channels()
        self._update_run_button_state()

        # Update Z spinboxes.
        min_z = min(ld.shape[0] for ld in self.loaders)
        self.spin_z_start.setRange(0, max(min_z - 1, 0))
        self.spin_z_end.setRange(0, max(min_z - 1, 0))
        self.spin_z_start.setValue(0)
        self.spin_z_end.setValue(min(min_z - 1, 99))

        # Registration ROI defaults: full X, 2 voxels in Y and full Z.
        nz, ny, nx = self._min_volume_shape()
        self.spin_reg_roi_x.setRange(1, max(nx, 1))
        self.spin_reg_roi_y.setRange(1, max(ny, 1))
        self.spin_reg_roi_z.setRange(1, max(nz, 1))
        self.spin_reg_roi_x.setValue(nx)
        self.spin_reg_roi_y.setValue(min(DEFAULT_ROI_Y, ny))
        self.spin_reg_roi_z.setValue(nz)
        self._apply_xy_lock_state()

    # ---- Pyramid Level Range ---------------------------------------- #

    def _setup_pyramid_controls(self) -> None:
        """Configure pyramid spinboxes based on the loaded data."""
        if self._input_format == "h5" and self.loaders:
            n_levels = self.loaders[0].num_levels
            if n_levels > 1:
                self.spin_pyramid_min.setMaximum(n_levels - 1)
                self.spin_pyramid_max.setMaximum(n_levels - 1)
                self.spin_pyramid_min.setValue(0)
                self.spin_pyramid_max.setValue(n_levels - 1)
                self._pyramid_min_level = 0
                self._pyramid_max_level = n_levels - 1

                descs = self.loaders[0].level_descriptions()
                self.lbl_pyramid_info.setText(
                    f"{n_levels} pyramid levels available:\n"
                    + "\n".join(descs)
                )
                self.spin_pyramid_min.setEnabled(True)
                self.spin_pyramid_max.setEnabled(True)
                self.btn_apply_pyramid.setEnabled(True)
                return

        self._disable_pyramid_controls(
            "No pyramid data loaded."
            if not self.loaders
            else "Single resolution (no pyramid)."
        )

    def _disable_pyramid_controls(self, message: str) -> None:
        self.lbl_pyramid_info.setText(message)
        self.spin_pyramid_min.setEnabled(False)
        self.spin_pyramid_max.setEnabled(False)
        self.btn_apply_pyramid.setEnabled(False)
        self.spin_pyramid_min.setValue(0)
        self.spin_pyramid_max.setValue(0)
        self.spin_pyramid_min.setMaximum(0)
        self.spin_pyramid_max.setMaximum(0)
        self._pyramid_min_level = 0
        self._pyramid_max_level = None

    def _on_apply_pyramid_range(self) -> None:
        min_lvl = self.spin_pyramid_min.value()
        max_lvl = self.spin_pyramid_max.value()
        if min_lvl > max_lvl:
            QMessageBox.warning(
                self,
                "Invalid Range",
                "Finest level must be ≤ coarsest level.",
            )
            return
        self._pyramid_min_level = min_lvl
        self._pyramid_max_level = max_lvl
        self._reload_layers_with_pyramid_range()

    def _reload_layers_with_pyramid_range(self) -> None:
        """Remove and re-add channel layers using the current pyramid range."""
        # Remove existing channel layers (and their low-res companions).
        self._progressive.detach()
        to_remove = [l for l in self.viewer.layers if l.name.startswith("ch")]
        for l in to_remove:
            self.viewer.layers.remove(l)

        for i, loader in enumerate(self.loaders):
            t = self.shift_manager[i]
            if (
                self._input_format == "h5"
                and hasattr(loader, "num_levels")
                and loader.num_levels > 1
            ):
                # Display-tiled arrays: napari then reads only the tiles in
                # view instead of 64 whole planes per zoomed-in redraw.
                subset = loader.display_subset(
                    self._pyramid_min_level,
                    self._pyramid_max_level,
                )
                if len(subset) > 1:
                    layer = self.viewer.add_image(
                        subset,
                        name=f"ch{i}_{t.filename}",
                        colormap=t.colormap,
                        blending="additive",
                        visible=True,
                        multiscale=True,
                    )
                else:
                    layer = self.viewer.add_image(
                        subset[0],
                        name=f"ch{i}_{t.filename}",
                        colormap=t.colormap,
                        blending="additive",
                        visible=True,
                    )
            else:
                layer = self.viewer.add_image(
                    getattr(loader, "display_array", loader.dask_array),
                    name=f"ch{i}_{t.filename}",
                    colormap=t.colormap,
                    blending="additive",
                    visible=True,
                )
            layer.reset_contrast_limits()

        self._apply_shift_offsets()
        if self.chk_lowres_nav.isChecked():
            self._progressive.attach(self._channel_layers())

    def _close_loaders(self) -> None:
        for ld in self.loaders:
            try:
                ld.close()
            except Exception:
                pass
        self.loaders.clear()
        # Close H5 file handles if any.
        if self._h5_file_manager is not None:
            self._h5_file_manager.close_all()
            self._h5_file_manager = None
        self._disable_pyramid_controls("No pyramid data loaded.")
        self._update_run_button_state()

    # ------------------------------------------------------------------ #
    # Callbacks — Shift Table
    # ------------------------------------------------------------------ #

    def _rebuild_shift_table(self) -> None:
        self._suppress_mip_update = True
        n = len(self.shift_manager)
        self.shift_table.setRowCount(n)
        has_confidence = bool(self._confidence_scores)

        for i in range(n):
            t = self.shift_manager[i]

            # Channel name
            name_item = QTableWidgetItem(t.filename)
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
            self.shift_table.setItem(i, 0, name_item)

            # Colormap label
            cmap_item = QTableWidgetItem(t.colormap)
            cmap_item.setFlags(cmap_item.flags() & ~Qt.ItemIsEditable)
            self.shift_table.setItem(i, 1, cmap_item)

            # X, Y, Z spinboxes
            for col, axis in [(2, "x"), (3, "y"), (4, "z")]:
                spin = QSpinBox()
                spin.setRange(-9999, 9999)
                spin.setValue(getattr(t, f"shift_{axis}"))
                locked_axis = axis in ("x", "y") and self._xy_locked()
                spin.setEnabled(not t.is_reference and not locked_axis)
                spin.valueChanged.connect(
                    self._make_shift_callback(i, axis)
                )
                self.shift_table.setCellWidget(i, col, spin)

            # Confidence column.
            if t.is_reference:
                conf_item = QTableWidgetItem("\u2014")
                conf_item.setFlags(conf_item.flags() & ~Qt.ItemIsEditable)
                conf_item.setTextAlignment(Qt.AlignCenter)
                self.shift_table.setItem(i, 5, conf_item)
            elif i in self._confidence_scores:
                conf = self._confidence_scores[i]
                r, g, b = confidence_color_rgb(conf)
                conf_item = QTableWidgetItem(f"{conf:.2f}")
                conf_item.setFlags(conf_item.flags() & ~Qt.ItemIsEditable)
                conf_item.setTextAlignment(Qt.AlignCenter)
                conf_item.setBackground(QColor(r, g, b, 80))
                conf_item.setForeground(QColor(r, g, b))
                self.shift_table.setItem(i, 5, conf_item)
            else:
                conf_item = QTableWidgetItem("\u2014")
                conf_item.setFlags(conf_item.flags() & ~Qt.ItemIsEditable)
                conf_item.setTextAlignment(Qt.AlignCenter)
                self.shift_table.setItem(i, 5, conf_item)

        # Show confidence guidance if we have scores.
        self.lbl_confidence_guide.setVisible(has_confidence)

        self._suppress_mip_update = False
        self._apply_shift_offsets()
        self._update_mip_panel()
        self._refresh_landmark_preview()

    def _make_shift_callback(self, channel_idx: int, axis: str):
        def _cb(value: int) -> None:
            self.shift_manager.set_shift(channel_idx, axis, value)
            self._apply_shift_offsets()
            self._update_mip_panel()
            self._refresh_landmark_preview()
        return _cb

    def _channel_layers(self) -> list[Any]:
        """The full-volume channel layers, in channel order (missing ones skipped)."""
        layers = []
        for i in range(len(self.shift_manager)):
            name = f"ch{i}_{self.shift_manager[i].filename}"
            if name in self.viewer.layers:
                layers.append(self.viewer.layers[name])
        return layers

    def _apply_shift_offsets(self) -> None:
        """Translate each channel layer by its shift (or back to 0).

        Moving the layer is a display transform only - nothing is re-read or
        recomputed - so the main XY view follows shift edits instantly.  It
        uses the same sign convention as ``apply_integer_shift``: positive
        shifts move the data toward higher indices.
        """
        show = getattr(self, "chk_shift_main_view", None)
        show = show is None or show.isChecked()
        for i in range(len(self.shift_manager)):
            name = f"ch{i}_{self.shift_manager[i].filename}"
            if name not in self.viewer.layers:
                continue
            layer = self.viewer.layers[name]
            t = self.shift_manager[i]
            zyx = tuple(float(v) for v in t.shift_zyx) if show else (0.0, 0.0, 0.0)
            translate = (0.0,) * (layer.ndim - 3) + zyx
            if tuple(layer.translate) != translate:
                layer.translate = translate
        self._progressive.sync_companions()

    # ---- Navigation responsiveness ---------------------------------- #

    @staticmethod
    def _async_render_enabled() -> bool:
        try:
            from napari.settings import get_settings

            return bool(get_settings().experimental.async_)
        except Exception:
            return False

    def _on_async_render_toggled(self, checked: bool) -> None:
        try:
            from napari.settings import get_settings

            get_settings().experimental.async_ = bool(checked)
        except Exception as exc:
            logger.warning("Could not change napari async rendering: %s", exc)

    def _on_lowres_nav_toggled(self, checked: bool) -> None:
        self._progressive.set_enabled(checked, self._channel_layers())

    def _on_reset_shifts(self) -> None:
        self.shift_manager.reset_all()
        self._confidence_scores.clear()
        self._rebuild_shift_table()

    # ------------------------------------------------------------------ #
    # Callbacks — Auto-Registration
    # ------------------------------------------------------------------ #

    def _on_run_registration(self) -> None:
        """Validate inputs and launch the registration worker thread."""
        if not self.loaders:
            QMessageBox.warning(self, "No Data", "Load data first.")
            return

        bounds = self._get_roi_bounds()
        if bounds is None:
            QMessageBox.warning(
                self, "No ROI", "Draw a rectangle ROI on the viewer first."
            )
            return

        y_start, y_end, x_start, x_end = bounds
        z_start = self.spin_z_start.value()
        z_end = self.spin_z_end.value() + 1  # inclusive → exclusive

        if z_end <= z_start:
            QMessageBox.warning(self, "Invalid Z", "Z end must be > Z start.")
            return

        # Determine which channels to register.
        channels_to_register = []
        for ch_i, chk in self._reg_channel_checkboxes:
            if chk.isChecked():
                channels_to_register.append(ch_i)

        if not channels_to_register:
            QMessageBox.warning(
                self, "No Channels", "Select at least one channel to register."
            )
            return

        # Validate sub-volume size vs search range.
        sr_xy = self.spin_sr_xy.value()
        sr_z = self.spin_sr_z.value()
        roi_nz = z_end - z_start
        roi_ny = y_end - y_start
        roi_nx = x_end - x_start

        if roi_nx < 2 * sr_xy or roi_ny < 2 * sr_xy or roi_nz < 2 * sr_z:
            QMessageBox.warning(
                self,
                "ROI Too Small",
                f"The ROI sub-volume ({roi_nx}\u00d7{roi_ny}\u00d7{roi_nz}) is smaller "
                f"than 2\u00d7 the search range ({2*sr_xy}\u00d7{2*sr_xy}\u00d7{2*sr_z}).\n\n"
                "Please increase the ROI size or decrease the search range.",
            )
            return

        # Build algorithm kwargs.
        algo_name = self.combo_algorithm.currentText()
        algo_kwargs: dict = {}
        if algo_name == "Phase Cross-Correlation":
            norm_text = self.combo_normalization.currentText()
            algo_kwargs["normalization"] = "phase" if norm_text == "Phase" else None

        # Warn if the sub-volume is large enough that CPU registration is
        # likely to run out of memory (FFT-based algorithms hold several
        # float64/complex128 copies of the whole sub-volume at once).
        est_bytes = estimate_registration_bytes((roi_nz, roi_ny, roi_nx), algo_name)
        available_bytes = psutil.virtual_memory().available
        if est_bytes > 0.7 * available_bytes:
            ans = QMessageBox.warning(
                self,
                "ROI May Be Too Large",
                f"Registering this sub-volume ({roi_nx}×{roi_ny}×{roi_nz} voxels) "
                f"with {algo_name} may need ~{est_bytes / (1024**3):.1f} GB of RAM, "
                f"but only ~{available_bytes / (1024**3):.1f} GB is currently available.\n\n"
                "This is likely to fail with an out-of-memory error. Consider "
                "shrinking the ROI rectangle or the Z range before running "
                "registration.\n\nRun anyway?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return

        ref_idx = self.shift_manager.reference_index
        if ref_idx is None:
            QMessageBox.warning(self, "No Reference", "No reference channel set.")
            return

        # Disable UI and start worker.
        self._set_ui_enabled(False)
        self.reg_progress_bar.setVisible(True)
        self.reg_progress_bar.setValue(0)
        self.lbl_reg_progress.setVisible(True)
        self.lbl_reg_progress.setText("Starting registration...")
        self.lbl_reg_result.setVisible(False)

        # Where to write registration diagnostics (performance_log.txt): the
        # chosen output directory if one is set, else the input data directory.
        outdir_text = self.lbl_outdir.text().strip()
        if self._is_raw_mode():
            # Never write logs inside the raw data folders.
            reg_log_dir: Path | None = None
        elif outdir_text:
            reg_log_dir = Path(outdir_text)
        elif self.loaders:
            reg_log_dir = self.loaders[ref_idx].path.parent
        else:
            reg_log_dir = None

        self._registration_worker = RegistrationWorker(
            loaders=self.loaders,
            reference_index=ref_idx,
            channels_to_register=channels_to_register,
            algorithm_name=algo_name,
            algorithm_kwargs=algo_kwargs,
            search_range_xy=sr_xy,
            search_range_z=sr_z,
            roi_bounds=bounds,
            z_start=z_start,
            z_end=z_end,
            background_subtraction=self.chk_bg_sub.isChecked(),
            gaussian_smoothing=self.chk_gaussian.isChecked(),
            use_gpu=gpu_available(),
            log_dir=reg_log_dir,
        )
        self._registration_worker.progress.connect(self._on_reg_progress)
        self._registration_worker.finished.connect(self._on_reg_finished)
        self._registration_worker.error.connect(self._on_reg_error)
        self._registration_worker.start()

    def _on_reg_progress(self, done: int, total: int, desc: str) -> None:
        if total > 0:
            pct = int(100 * done / total)
            self.reg_progress_bar.setValue(pct)
        self.lbl_reg_progress.setText(desc)

    def _on_reg_finished(self, results: list) -> None:
        self._set_ui_enabled(True)
        self.reg_progress_bar.setVisible(False)
        self.lbl_reg_progress.setVisible(False)

        if not results:
            self.lbl_reg_result.setText("No registration results.")
            self.lbl_reg_result.setVisible(True)
            return

        # Apply results to the shift manager and store confidence.
        sr_xy = self.spin_sr_xy.value()
        sr_z = self.spin_sr_z.value()
        warnings: list[str] = []
        low_confidence_channels: list[str] = []
        confidences: list[float] = []

        locked = self._xy_locked()
        for ch_i, result in results:
            self.shift_manager.set_shift(ch_i, "x", 0 if locked else result.shift_x)
            self.shift_manager.set_shift(ch_i, "y", 0 if locked else result.shift_y)
            self.shift_manager.set_shift(ch_i, "z", result.shift_z)
            self._confidence_scores[ch_i] = result.confidence
            confidences.append(result.confidence)

            # Check if shift hit search range limit. A range of 0 means the
            # axis is not searched, so it has no limit to hit.
            if sr_xy > 0 and (abs(result.shift_x) >= sr_xy or abs(result.shift_y) >= sr_xy):
                warnings.append(
                    f"ch{ch_i}: XY shift hit search range limit. "
                    "Consider increasing the XY search range."
                )
            if sr_z > 0 and abs(result.shift_z) >= sr_z:
                warnings.append(
                    f"ch{ch_i}: Z shift hit search range limit. "
                    "Consider increasing the Z search range."
                )

            if result.confidence < CONFIDENCE_LOW:
                t = self.shift_manager[ch_i]
                low_confidence_channels.append(f"ch{ch_i} ({t.filename})")

        # Rebuild shift table with new values and confidence.
        self._rebuild_shift_table()

        # Build result summary.
        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        summary_lines = [f"Registration complete. Average confidence: {avg_conf:.2f}"]

        if low_confidence_channels:
            summary_lines.append(
                f"\u26a0 Low confidence for: {', '.join(low_confidence_channels)}. "
                "Consider manual adjustment."
            )

        for w in warnings:
            summary_lines.append(f"\u26a0 {w}")

        if all(c < CONFIDENCE_LOW for c in confidences):
            summary_lines.append(
                "\u26a0 All channels have low confidence. Try a different algorithm, "
                "enable preprocessing, or use an ROI with more structural content."
            )

        self.lbl_reg_result.setText("\n".join(summary_lines))
        self.lbl_reg_result.setVisible(True)

    def _on_reg_error(self, tb: str) -> None:
        self._set_ui_enabled(True)
        self.reg_progress_bar.setVisible(False)
        self.lbl_reg_progress.setVisible(False)
        QMessageBox.critical(self, "Registration Error", f"Registration failed:\n{tb}")

    # ------------------------------------------------------------------ #
    # Callbacks — ROI Preview
    # ------------------------------------------------------------------ #

    def _ensure_shapes_layer(self) -> None:
        """Create the ROI shapes layer if it does not exist yet."""
        if self._shapes_layer is None or self._shapes_layer not in self.viewer.layers:
            self._shapes_layer = self.viewer.add_shapes(
                name="ROI",
                shape_type="rectangle",
                edge_color="white",
                face_color="transparent",
                edge_width=2,
            )
            # After drawing, update the run button state.
            self._shapes_layer.events.data.connect(
                lambda _: self._update_run_button_state()
            )

    def _on_draw_roi(self) -> None:
        """Activate the rectangle drawing tool in napari."""
        self._ensure_shapes_layer()
        self.viewer.layers.selection.active = self._shapes_layer
        self._shapes_layer.mode = "add_rectangle"

    def _min_volume_shape(self) -> tuple[int, int, int]:
        """(nz, ny, nx) shared by all loaded channels."""
        return (
            min(ld.shape[0] for ld in self.loaders),
            min(ld.shape[1] for ld in self.loaders),
            min(ld.shape[2] for ld in self.loaders),
        )

    def _on_toggle_reg_roi_size(self, expanded: bool) -> None:
        self.btn_reg_roi_size.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self._reg_roi_size_container.setVisible(expanded)

    def _on_add_registration_roi(self) -> None:
        """Add a rectangle ROI centred in the volume using the configured sizes.

        With the defaults this is a 2-voxel-tall slab at the Y midpoint that
        spans the full X width and the full Z depth.
        """
        if not self.loaders:
            QMessageBox.warning(self, "No Data", "Load data first.")
            return

        def centred(size: int, extent: int) -> tuple[int, int]:
            size = max(1, min(size, extent))
            start = extent // 2 - size // 2
            return start, start + size

        nz, ny, nx = self._min_volume_shape()
        x_start, x_end = centred(self.spin_reg_roi_x.value(), nx)
        y_start, y_end = centred(self.spin_reg_roi_y.value(), ny)
        z_start, z_end = centred(self.spin_reg_roi_z.value(), nz)

        self._ensure_shapes_layer()
        rect = np.array(
            [
                [y_start, x_start],
                [y_start, x_end],
                [y_end, x_end],
                [y_end, x_start],
            ],
            dtype=float,
        )
        self._shapes_layer.add(rect, shape_type="rectangle")
        self._shapes_layer.mode = "pan_zoom"

        self.spin_z_start.setValue(z_start)
        self.spin_z_end.setValue(z_end - 1)  # exclusive → inclusive
        self._update_run_button_state()

    def _get_roi_bounds(self) -> tuple[int, int, int, int] | None:
        """Extract the bounding box of the last drawn rectangle.

        The rectangle can be drawn (or dragged) partially or fully outside
        the loaded volume's extent, since napari does not constrain shape
        drawing to the image bounds. Clip to ``[0, min_shape)`` so the
        resulting sub-volume always overlaps real data — otherwise
        ``extract_subvolume`` can silently return a zero-length axis, which
        later crashes FFT-based registration with "Invalid number of FFT
        data points (0)".

        Returns (y_start, y_end, x_start, x_end) or None.
        """
        if self._shapes_layer is None or len(self._shapes_layer.data) == 0:
            return None
        rect = self._shapes_layer.data[-1]  # Last drawn shape
        # rect is Nx2 array of (row, col) vertices
        ys = rect[:, 0]
        xs = rect[:, 1]
        y_start, y_end = int(ys.min()), int(ys.max())
        x_start, x_end = int(xs.min()), int(xs.max())

        if self.loaders:
            max_y = min(ld.shape[1] for ld in self.loaders)
            max_x = min(ld.shape[2] for ld in self.loaders)
            y_start = max(0, min(y_start, max_y))
            y_end = max(0, min(y_end, max_y))
            x_start = max(0, min(x_start, max_x))
            x_end = max(0, min(x_end, max_x))

        return y_start, y_end, x_start, x_end

    def _on_load_preview(self) -> None:
        if not self.loaders:
            QMessageBox.warning(self, "No Data", "Load data first.")
            return

        bounds = self._get_roi_bounds()
        if bounds is None:
            QMessageBox.warning(
                self, "No ROI", "Draw a rectangle ROI on the viewer first."
            )
            return

        y_start, y_end, x_start, x_end = bounds
        z_start = self.spin_z_start.value()
        z_end = self.spin_z_end.value() + 1  # make inclusive→exclusive

        if z_end <= z_start:
            QMessageBox.warning(self, "Invalid Z", "Z end must be > Z start.")
            return

        if not self.shift_manager.has_any_shift():
            QMessageBox.information(
                self,
                "No Shifts",
                "No shifts are specified — preview will be identical to the original.",
            )

        # Clear previous previews.
        self._on_clear_preview()

        # Cache unshifted sub-volumes for MIP auto-update.
        self._raw_subvolumes.clear()
        self._preview_z_start = z_start
        for loader in self.loaders:
            self._raw_subvolumes.append(
                extract_subvolume(
                    loader.dask_array, z_start, z_end,
                    y_start, y_end, x_start, x_end,
                )
            )

        # Generate shifted previews and add as layers.
        from shifter.utils import apply_integer_shift

        shifted_volumes: list[np.ndarray] = []
        colormaps: list[str] = []
        for i, raw in enumerate(self._raw_subvolumes):
            t = self.shift_manager[i]
            if t.shift_z == 0 and t.shift_y == 0 and t.shift_x == 0:
                shifted = raw
            else:
                shifted = apply_integer_shift(raw, t.shift_zyx)
            shifted_volumes.append(shifted)
            colormaps.append(t.colormap)

            layer_name = f"{t.filename}_preview_corrected"
            self._preview_layer_names.append(layer_name)
            preview_layer = self.viewer.add_image(
                shifted,
                name=layer_name,
                colormap=t.colormap,
                blending="additive",
                translate=(z_start, y_start, x_start),
                visible=True,
            )
            preview_layer.reset_contrast_limits()

        # Build and display MIP panel.
        self._build_and_show_mip(shifted_volumes, colormaps)

    def _on_clear_preview(self) -> None:
        for name in self._preview_layer_names:
            try:
                self.viewer.layers.remove(self.viewer.layers[name])
            except (KeyError, ValueError):
                pass
        self._preview_layer_names.clear()

        # Remove MIP channel layers and crosshair overlay.
        for name in self._mip_channel_layer_names:
            try:
                self.viewer.layers.remove(self.viewer.layers[name])
            except (KeyError, ValueError):
                pass
        self._mip_channel_layer_names.clear()
        try:
            self.viewer.layers.remove(self.viewer.layers[self._mip_crosshair_name])
        except (KeyError, ValueError):
            pass

        self._raw_subvolumes.clear()
        self._shifted_subvolumes = []
        self._mip_xy_z = None
        self._mip_sub_dims = None
        self._disconnect_dims_events()

    # ------------------------------------------------------------------ #
    # MIP Panel
    # ------------------------------------------------------------------ #

    def _build_and_show_mip(
        self,
        shifted_volumes: list[np.ndarray],
        colormaps: list[str],
    ) -> None:
        """Compute per-channel MIP panels and add them as napari layers."""
        nz, ny, nx = shifted_volumes[0].shape
        self._mip_sub_dims = (nz, ny, nx)
        self._shifted_subvolumes = list(shifted_volumes)
        sub_z = self._current_sub_z()
        self._mip_xy_z = sub_z

        # Position the MIP panels below the full volume.
        full_y = self.loaders[0].shape[1] if self.loaders else 0
        self._mip_translate = (full_y + 30, 0)

        # Remove any existing MIP layers.
        for name in self._mip_channel_layer_names:
            try:
                self.viewer.layers.remove(self.viewer.layers[name])
            except (KeyError, ValueError):
                pass
        self._mip_channel_layer_names.clear()
        try:
            self.viewer.layers.remove(self.viewer.layers[self._mip_crosshair_name])
        except (KeyError, ValueError):
            pass

        # Create a per-channel MIP layer for each channel.
        for i, (vol, cmap) in enumerate(zip(shifted_volumes, colormaps)):
            plane_xy, mip_xz, mip_yz = compute_ortho_views(vol, sub_z)
            panel = assemble_channel_panel(plane_xy, mip_xz, mip_yz, gap=self._mip_gap)
            t = self.shift_manager[i]
            layer_name = f"MIP ch{i}_{t.filename}"
            self._mip_channel_layer_names.append(layer_name)
            mip_layer = self.viewer.add_image(
                panel,
                name=layer_name,
                colormap=cmap,
                blending="additive",
                translate=self._mip_translate,
                interpolation2d="nearest",
            )
            # Contrast from the whole volume, so scrolling Z does not need
            # re-contrasting and planes are comparable.
            mip_layer.contrast_limits = self._panel_contrast(vol)

        # Add crosshair overlay on top.
        crosshair = self._build_crosshair_image()
        self.viewer.add_image(
            crosshair,
            name=self._mip_crosshair_name,
            colormap="gray",
            blending="additive",
            translate=self._mip_translate,
            interpolation2d="nearest",
            opacity=0.6,
        )

        # Connect dims slider for interactive crosshair tracking.
        self._connect_dims_events()

    def _build_crosshair_image(self) -> np.ndarray:
        """Build crosshair overlay at the current viewer Z position."""
        if self._mip_sub_dims is None:
            return np.zeros((1, 1), dtype=np.float32)
        nz, ny, nx = self._mip_sub_dims
        sub_z = self._current_sub_z()
        return build_crosshair_overlay(
            ny, nx, nz,
            center_y=ny // 2,
            center_x=nx // 2,
            center_z=sub_z,
            gap=self._mip_gap,
        )

    def _current_sub_z(self) -> int:
        """Current viewer Z as an index into the preview sub-volume (clamped)."""
        if self._mip_sub_dims is None:
            return 0
        nz = self._mip_sub_dims[0]
        # World Z (not the slider index): channel layers may be translated by
        # their shift, so the slider range need not start at 0.
        current_z = int(round(float(self.viewer.dims.point[0])))
        return max(0, min(current_z - self._preview_z_start, nz - 1))

    @staticmethod
    def _panel_contrast(vol: np.ndarray) -> tuple[float, float]:
        lo, hi = float(vol.min()), float(vol.max())
        return (lo, hi) if hi > lo else (lo, lo + 1.0)

    def _update_mip_xy_planes(self) -> None:
        """Swap the XY plane of each channel panel for the current Z."""
        if self._mip_sub_dims is None or not self._shifted_subvolumes:
            return
        sub_z = self._current_sub_z()
        if sub_z == self._mip_xy_z:
            return
        self._mip_xy_z = sub_z
        _nz, ny, nx = self._mip_sub_dims
        for i, vol in enumerate(self._shifted_subvolumes):
            layer_name = f"MIP ch{i}_{self.shift_manager[i].filename}"
            if layer_name not in self.viewer.layers:
                continue
            layer = self.viewer.layers[layer_name]
            panel = np.array(layer.data, copy=True)
            panel[:ny, :nx] = vol[sub_z]
            layer.data = panel

    def _update_mip_panel(self) -> None:
        """Re-apply current shifts to cached sub-volumes and refresh MIP layers."""
        if self._suppress_mip_update or not self._raw_subvolumes:
            return

        from shifter.utils import apply_integer_shift

        shifted: list[np.ndarray] = []
        for i, raw in enumerate(self._raw_subvolumes):
            t = self.shift_manager[i]
            if t.shift_z == 0 and t.shift_y == 0 and t.shift_x == 0:
                shifted.append(raw)
            else:
                shifted.append(apply_integer_shift(raw, t.shift_zyx))

        nz, ny, nx = shifted[0].shape
        self._mip_sub_dims = (nz, ny, nx)
        self._shifted_subvolumes = shifted
        sub_z = self._current_sub_z()
        self._mip_xy_z = sub_z

        # Update each per-channel panel.
        for i, vol in enumerate(shifted):
            t = self.shift_manager[i]
            layer_name = f"MIP ch{i}_{t.filename}"
            plane_xy, mip_xz, mip_yz = compute_ortho_views(vol, sub_z)
            panel = assemble_channel_panel(plane_xy, mip_xz, mip_yz, gap=self._mip_gap)
            try:
                self.viewer.layers[layer_name].data = panel
            except KeyError:
                pass

        # Update crosshair overlay.
        crosshair = self._build_crosshair_image()
        try:
            self.viewer.layers[self._mip_crosshair_name].data = crosshair
        except KeyError:
            pass

        # Also update the 3D preview layers with the new shifted data.
        for i, vol in enumerate(shifted):
            t = self.shift_manager[i]
            layer_name = f"{t.filename}_preview_corrected"
            try:
                self.viewer.layers[layer_name].data = vol
            except KeyError:
                pass

    def _on_dims_changed(self, event: Any = None) -> None:
        """Follow the Z slider: new XY plane and redrawn crosshairs."""
        if self._mip_sub_dims is None:
            return
        self._update_mip_xy_planes()
        crosshair = self._build_crosshair_image()
        try:
            self.viewer.layers[self._mip_crosshair_name].data = crosshair
        except KeyError:
            pass

    def _connect_dims_events(self) -> None:
        if not self._dims_connected:
            self.viewer.dims.events.current_step.connect(self._on_dims_changed)
            self._dims_connected = True

    def _disconnect_dims_events(self) -> None:
        if self._dims_connected:
            try:
                self.viewer.dims.events.current_step.disconnect(self._on_dims_changed)
            except Exception:
                pass
            self._dims_connected = False

    # ------------------------------------------------------------------ #
    # Callbacks — Export
    # ------------------------------------------------------------------ #

    def _on_select_output_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if path:
            self.lbl_outdir.setText(path)

    def _on_export(self) -> None:
        if not self.loaders:
            QMessageBox.warning(self, "No Data", "Load data first.")
            return

        outdir = self.lbl_outdir.text().strip()
        if not outdir:
            QMessageBox.warning(self, "No Output Dir", "Select an output directory.")
            return

        outdir_path = Path(outdir)

        # Determine export region (full volume or ROI).
        roi: tuple[int, int, int, int, int, int] | None = None
        if self.radio_export_roi.isChecked():
            bounds = self._get_roi_bounds()
            if bounds is None:
                QMessageBox.warning(
                    self, "No ROI",
                    "ROI export is selected but no ROI rectangle has been drawn.\n"
                    "Draw an ROI rectangle first, or switch to Full volume export.",
                )
                return
            y_start, y_end, x_start, x_end = bounds
            z_start = self.spin_z_start.value()
            z_end = self.spin_z_end.value() + 1  # inclusive → exclusive
            if z_end <= z_start:
                QMessageBox.warning(self, "Invalid Z", "Z end must be > Z start.")
                return
            roi = (z_start, z_end, y_start, y_end, x_start, x_end)

        # Check for existing corrected files.
        if roi:
            suffix = "_corrected_roi"
        elif self._input_format == "h5":
            # Full-volume H5 export keeps original filenames so companion
            # Imaris/BigDataViewer headers keep working.
            suffix = ""
        else:
            suffix = "_corrected"

        if self._input_format == "h5":
            out_names = [
                h5_output_filename(t.filename, suffix)
                for t in self.shift_manager.transforms
            ]
        else:
            channel_dicts = self.shift_manager.to_channel_dicts(output_suffix=suffix)
            out_names = [d["filename_corrected"] for d in channel_dicts]

        existing = [name for name in out_names if (outdir_path / name).exists()]

        # An H5 export writes companion header files (.ims, *_bdv.h5, *_bdv.xml)
        # from the input directory: copied verbatim for a full-volume export with
        # pyramids; rewritten to a single (full-resolution) level when pyramids
        # are off; and regenerated with the ROI's dimensions/filenames for an ROI
        # export.
        write_pyramids = self.chk_write_pyramids.isChecked()
        header_files: list[Path] = []
        if self._input_format == "h5":
            header_files = find_companion_header_files(self.loaders[0].path.parent)
            existing.extend(
                f.name for f in header_files if (outdir_path / f.name).exists()
            )

        if existing:
            ans = QMessageBox.question(
                self,
                "Overwrite?",
                f"The following files already exist and will be overwritten:\n"
                + "\n".join(f"  {f}" for f in existing)
                + "\n\nContinue?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return

        # Build confirmation dialog.
        ram_pct = self.slider_ram.value()
        sizes = estimate_output_sizes(
            self.loaders, roi=roi, include_pyramids=write_pyramids
        )
        ref_shape = self.loaders[0].shape

        lines = ["Shifts to apply:\n"]
        for i, t in enumerate(self.shift_manager.transforms):
            tag = " (reference)" if t.is_reference else ""
            lines.append(
                f"  ch{i} {t.filename}{tag}: "
                f"X={t.shift_x:+d}, Y={t.shift_y:+d}, Z={t.shift_z:+d}"
            )
            # Edges that become zeros (only relevant for full volume export).
            if roi is None:
                for axis, val, dim_name in [
                    (t.shift_x, ref_shape[2], "X"),
                    (t.shift_y, ref_shape[1], "Y"),
                    (t.shift_z, ref_shape[0], "Z"),
                ]:
                    if axis != 0:
                        side = "end" if axis > 0 else "start"
                        lines.append(
                            f"      {dim_name}: {abs(axis)} zero-padded voxels at {side}"
                        )

        if roi is not None:
            rz_s, rz_e, ry_s, ry_e, rx_s, rx_e = roi
            out_nx, out_ny, out_nz = rx_e - rx_s, ry_e - ry_s, rz_e - rz_s
            lines.append(f"\nExport region: ROI only")
            lines.append(f"ROI bounds: X=[{rx_s},{rx_e}] Y=[{ry_s},{ry_e}] Z=[{rz_s},{rz_e}]")
            lines.append(f"Output dimensions: {out_nx}x{out_ny}x{out_nz} (XYZ)")
        else:
            lines.append(f"\nExport region: Full volume")
            lines.append(f"Output dimensions: {ref_shape[2]}x{ref_shape[1]}x{ref_shape[0]} (XYZ)")

        if header_files:
            if roi is not None:
                note = " (regenerated for the ROI)"
            elif not write_pyramids:
                note = " (rewritten to single resolution)"
            else:
                note = ""
            lines.append(
                f"\nCompanion header files{note}: "
                + ", ".join(f.name for f in header_files)
            )

        total_bytes = sum(sizes)
        if self._input_format == "h5":
            size_note = (
                " (incl. regenerated pyramids)" if write_pyramids
                else " (pyramid layers disabled)"
            )
        else:
            size_note = ""
        lines.append(
            f"Estimated total output size{size_note}: "
            f"{total_bytes / (1024**3):.2f} GB"
        )
        lines.append(f"RAM allocation: {ram_pct}%")

        ans = QMessageBox.question(
            self,
            "Confirm Export",
            "\n".join(lines),
            QMessageBox.Ok | QMessageBox.Cancel,
        )
        if ans != QMessageBox.Ok:
            return

        # Disable UI and start export.
        self._set_ui_enabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.lbl_progress.setVisible(True)
        self.lbl_progress.setText("Starting export...")

        self._export_worker = ExportWorker(
            self.loaders,
            self.shift_manager,
            outdir_path,
            ram_pct,
            self.spin_voxel_xy.value(),
            self.spin_voxel_z.value(),
            input_format=self._input_format,
            roi=roi,
            write_pyramids=write_pyramids,
        )
        self._export_worker.progress.connect(self._on_export_progress)
        self._export_worker.finished.connect(self._on_export_finished)
        self._export_worker.error.connect(self._on_export_error)
        self._export_worker.start()

    def _on_export_progress(self, done: int, total: int) -> None:
        if total > 0:
            pct = int(100 * done / total)
            self.progress_bar.setValue(pct)
            done_gb = done / (1024**3)
            total_gb = total / (1024**3)
            self.lbl_progress.setText(
                f"Processing: {done_gb:.2f}/{total_gb:.2f} GB written ({pct}%)"
            )

    def _on_export_finished(self, meta_path: str) -> None:
        self._set_ui_enabled(True)
        self.progress_bar.setVisible(False)
        self.lbl_progress.setVisible(False)
        if meta_path:
            written_gb = ""
            try:
                from shifter.utils import load_metadata

                meta = load_metadata(Path(meta_path))
                if "bytes_written_gb" in meta:
                    written_gb = f"\nTotal data written: {meta['bytes_written_gb']:.2f} GB"
            except Exception:
                pass
            out_dir = Path(meta_path).parent
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Information)
            box.setWindowTitle("Export Complete")
            box.setText(
                f"All channels exported successfully.\n"
                f"Output folder: {out_dir}\n"
                f"Metadata: {meta_path}{written_gb}"
            )
            open_btn = box.addButton("Open", QMessageBox.ActionRole)
            close_btn = box.addButton("Close", QMessageBox.RejectRole)
            box.setDefaultButton(close_btn)
            box.exec_() if hasattr(box, "exec_") else box.exec()
            if box.clickedButton() is open_btn:
                self._open_in_file_browser(out_dir)
        else:
            QMessageBox.information(self, "Cancelled", "Export was cancelled.")

    @staticmethod
    def _open_in_file_browser(path: Path) -> None:
        """Reveal *path* in the OS file browser (Explorer / Finder / xdg-open)."""
        import subprocess
        import sys

        try:
            if sys.platform.startswith("win"):
                # os.startfile is Windows-only; opens the folder in Explorer.
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            logger.warning("Could not open %s in file browser: %s", path, exc)

    def _on_export_error(self, tb: str) -> None:
        self._set_ui_enabled(True)
        self.progress_bar.setVisible(False)
        self.lbl_progress.setVisible(False)
        QMessageBox.critical(self, "Export Error", f"Export failed:\n{tb}")

    # ---- Deformable (deedsBCV) ROI preview + export ------------------ #

    def _validate_deformable_roi(self):
        """Shared pre-flight for the deformable preview/export actions.

        Returns ``(bounds, z_start, z_end, ref_idx, channels)`` or ``None`` if a
        validation dialog was shown.
        """
        if not self.loaders:
            QMessageBox.warning(self, "No Data", "Load data first.")
            return None
        bounds = self._get_roi_bounds()
        if bounds is None:
            QMessageBox.warning(
                self, "No ROI",
                "Deformable registration operates on a drawn ROI. Draw an ROI "
                "rectangle and set the Z range first.",
            )
            return None
        y_start, y_end, x_start, x_end = bounds
        z_start = self.spin_z_start.value()
        z_end = self.spin_z_end.value() + 1  # inclusive → exclusive
        if z_end <= z_start:
            QMessageBox.warning(self, "Invalid Z", "Z end must be > Z start.")
            return None

        from shifter.registration.deeds_deformable import GRID_SPACING

        min_size = 2 * max(GRID_SPACING)
        roi_nz, roi_ny, roi_nx = z_end - z_start, y_end - y_start, x_end - x_start
        if min(roi_nz, roi_ny, roi_nx) < min_size:
            QMessageBox.warning(
                self, "ROI Too Small",
                f"Deformable registration needs an ROI of at least {min_size} "
                f"voxels per axis (including the Z range). This ROI is "
                f"{roi_nx}×{roi_ny}×{roi_nz}.\n\nEnlarge the ROI rectangle or the "
                "Z range.",
            )
            return None

        ref_idx = self.shift_manager.reference_index
        if ref_idx is None:
            QMessageBox.warning(self, "No Reference", "No reference channel set.")
            return None
        channels = [ch for ch, chk in self._reg_channel_checkboxes if chk.isChecked()]
        if not channels:
            QMessageBox.warning(
                self, "No Channels",
                "Select at least one channel (in Auto-Registration) to correct "
                "deformably.",
            )
            return None
        return bounds, z_start, z_end, ref_idx, channels

    def _on_preview_deformable(self) -> None:
        validated = self._validate_deformable_roi()
        if validated is None:
            return
        bounds, z_start, z_end, ref_idx, channels = validated

        # Clear any existing preview layers so the deformable preview is distinct.
        self._on_clear_preview()

        self._set_ui_enabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.lbl_progress.setVisible(True)
        self.lbl_progress.setText("Starting deformable preview...")

        colormaps = {t.channel_index: t.colormap for t in self.shift_manager.transforms}
        filenames = {t.channel_index: t.filename for t in self.shift_manager.transforms}

        self._deformable_preview_worker = DeformablePreviewWorker(
            loaders=self.loaders,
            reference_index=ref_idx,
            channels_to_register=channels,
            roi_bounds=bounds,
            z_start=z_start,
            z_end=z_end,
            background_subtraction=self.chk_bg_sub.isChecked(),
            gaussian_smoothing=self.chk_gaussian.isChecked(),
            use_gpu=gpu_available(),
            colormaps=colormaps,
            filenames=filenames,
        )
        self._deformable_preview_worker.progress.connect(self._on_deformable_progress)
        self._deformable_preview_worker.finished.connect(
            self._on_deformable_preview_finished
        )
        self._deformable_preview_worker.error.connect(self._on_deformable_error)
        self._deformable_preview_worker.start()

    def _on_deformable_preview_finished(self, payload) -> None:
        self._set_ui_enabled(True)
        self.progress_bar.setVisible(False)
        self.lbl_progress.setVisible(False)

        layers, translate = payload
        for name, array, colormap in layers:
            self._preview_layer_names.append(name)
            layer = self.viewer.add_image(
                array,
                name=name,
                colormap=colormap,
                blending="additive",
                translate=translate,
                visible=True,
            )
            layer.reset_contrast_limits()

    # ---- Deformable (deedsBCV) ROI export ---------------------------- #

    def _on_export_deformable(self) -> None:
        outdir = self.lbl_outdir.text().strip()
        if not outdir:
            QMessageBox.warning(self, "No Output Dir", "Select an output directory.")
            return
        outdir_path = Path(outdir)

        validated = self._validate_deformable_roi()
        if validated is None:
            return
        bounds, z_start, z_end, ref_idx, channels = validated

        # Deformable output is always BigTIFF, so force a .tif name regardless of
        # the input format — otherwise an H5 input would yield a .h5-named file
        # containing TIFF bytes.
        output_names = {
            t.channel_index: _deformable_output_name(t.filename)
            for t in self.shift_manager.transforms
        }
        existing = [
            output_names[c]
            for c in range(len(self.loaders))
            if (outdir_path / output_names[c]).exists()
        ]
        if existing:
            shown = "\n".join(existing[:10]) + ("\n..." if len(existing) > 10 else "")
            ans = QMessageBox.question(
                self, "Overwrite?",
                f"These files exist and will be overwritten:\n{shown}\n\nContinue?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return

        self._set_ui_enabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.lbl_progress.setVisible(True)
        self.lbl_progress.setText("Starting deformable export...")

        # GPU is used when available; the solver falls back to CPU per-op on any
        # failure (e.g. out of memory), so enabling it here is safe.
        self._deformable_worker = DeformableExportWorker(
            loaders=self.loaders,
            reference_index=ref_idx,
            channels_to_register=channels,
            roi_bounds=bounds,
            z_start=z_start,
            z_end=z_end,
            background_subtraction=self.chk_bg_sub.isChecked(),
            gaussian_smoothing=self.chk_gaussian.isChecked(),
            use_gpu=gpu_available(),
            output_dir=outdir_path,
            output_names=output_names,
        )
        self._deformable_worker.progress.connect(self._on_deformable_progress)
        self._deformable_worker.finished.connect(self._on_deformable_finished)
        self._deformable_worker.error.connect(self._on_deformable_error)
        self._deformable_worker.start()

    def _on_deformable_progress(self, done: int, total: int, desc: str) -> None:
        if total > 0:
            self.progress_bar.setValue(int(100 * done / total))
        self.lbl_progress.setText(desc)

    def _on_deformable_finished(self, outdir: str) -> None:
        self._set_ui_enabled(True)
        self.progress_bar.setVisible(False)
        self.lbl_progress.setVisible(False)
        QMessageBox.information(
            self, "Deformable Export Complete",
            f"Corrected ROI volumes written to:\n{outdir}",
        )

    def _on_deformable_error(self, tb: str) -> None:
        self._set_ui_enabled(True)
        self.progress_bar.setVisible(False)
        self.lbl_progress.setVisible(False)
        QMessageBox.critical(
            self, "Deformable Export Error", f"Deformable export failed:\n{tb}"
        )

    def _set_ui_enabled(self, enabled: bool) -> None:
        """Enable or disable all interactive widgets."""
        for w in [
            self.combo_format,
            self.btn_select_dir,
            self.btn_load,
            self.btn_reset_shifts,
            self.btn_draw_roi,
            self.btn_load_preview,
            self.btn_clear_preview,
            self.btn_select_outdir,
            self.btn_export,
            self.btn_preview_deformable,
            self.btn_export_deformable,
            self.slider_ram,
            self.chk_write_pyramids,
            self.file_table,
            self.shift_table,
            self.btn_run_registration,
            self.btn_add_reg_roi,
            self.spin_reg_roi_x,
            self.spin_reg_roi_y,
            self.spin_reg_roi_z,
            self.combo_algorithm,
            self.spin_sr_xy,
            self.spin_sr_z,
            self.chk_bg_sub,
            self.chk_gaussian,
            self.radio_export_full,
            self.radio_export_roi,
            self.combo_mode,
            self.btn_select_raw,
            self.combo_raw_tp,
            self.chk_lock_xy,
        ]:
            w.setEnabled(enabled)
        self.btn_choose_tile.setEnabled(enabled and self._raw_experiment is not None)
        if enabled:
            self._apply_xy_lock_state()
        else:
            self.btn_write_landmarks.setEnabled(False)
