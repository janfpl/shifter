"""Low-resolution-first navigation for multiscale channel layers.

Adapted from the progressive (scrub) loading widget of napari-imaris-loader.

For every multiscale channel layer a hidden, single-level low-resolution
"companion" layer is created that overlays the channel exactly.  While the
user zooms, pans or scrolls through Z, the companion is shown and the
full-resolution layer is hidden, so napari never has to load full-resolution
tiles mid-gesture.  Shortly after the interaction stops (debounced), the
full-resolution layer is shown again and refines the view.

When napari renders asynchronously (``experimental.async_``), the refine
happens in a background thread: the companion stays on screen until the
full-resolution slice has arrived, and the full-resolution layer is kept at
zero opacity until then, so neither a stale plane nor a doubled (additive)
image is ever shown.

When the companion's pyramid level is small enough it is read fully into RAM
in a background thread, so navigating triggers no disk reads at all.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from qtpy.QtCore import QTimer

logger = logging.getLogger(__name__)

COMPANION_SUFFIX = " [low-res]"

# Properties copied from the full-resolution layer to its companion every time
# the companion is shown, so contrast/colour/shift edits are always honoured.
_SYNCED_PROPS = (
    "colormap",
    "contrast_limits",
    "gamma",
    "opacity",
    "blending",
    "interpolation2d",
)


def _levels(data: Any) -> Sequence | None:
    """Return a multiscale layer's data as a sequence of levels, else None.

    napari wraps multiscale data in ``MultiScaleData``, which is a
    ``Sequence`` but not a ``list``; a plain array is not a ``Sequence``.
    """
    if isinstance(data, (str, bytes)) or not isinstance(data, Sequence):
        return None
    try:
        return data if len(data) >= 1 else None
    except TypeError:
        return None


def choose_level(shapes: Sequence[tuple[int, ...]], max_pixels: int) -> int:
    """Finest level whose largest XY side fits in ``max_pixels``.

    Falls back to the coarsest level when none fits.
    """
    for i, shape in enumerate(shapes):
        if max(shape[-2:]) <= max_pixels:
            return i
    return len(shapes) - 1


def _camera(viewer: Any) -> Any:
    """The viewer camera (``viewer.scene.camera`` on napari >= 0.9)."""
    scene = getattr(viewer, "scene", None)
    return getattr(scene, "camera", None) or viewer.camera


def _async_enabled() -> bool:
    try:
        from napari.settings import get_settings

        return bool(get_settings().experimental.async_)
    except Exception:
        return False


class _Pair:
    """A full-resolution layer and its low-resolution companion."""

    __slots__ = ("parent", "companion", "was_visible", "opacity", "settling", "hidden")

    def __init__(self, parent: Any, companion: Any) -> None:
        self.parent = parent
        self.companion = companion
        self.was_visible = bool(parent.visible)  # user visibility to restore
        self.opacity = float(parent.opacity)     # user opacity to restore
        self.settling = False                    # waiting for full-res slice
        self.hidden = False                      # parent hidden by us


class ProgressiveDisplay:
    """Shows low-res companions while navigating, full-res once settled.

    Parameters
    ----------
    viewer : napari.Viewer
    pause_ms : int
        Delay after the last zoom/pan/scroll before full resolution returns.
    max_pixels : int
        Largest XY size of the companion level.
    ram_budget_bytes : int
        Companion levels up to this size (per channel) are read into RAM.
    """

    SETTLE_TIMEOUT_MS = 30_000

    def __init__(
        self,
        viewer: Any,
        pause_ms: int = 300,
        max_pixels: int = 1536,
        ram_budget_bytes: int = 512 * 2**20,
    ) -> None:
        self.viewer = viewer
        self.pause_ms = pause_ms
        self.max_pixels = max_pixels
        self.ram_budget_bytes = ram_budget_bytes
        self.enabled = True
        self._pairs: list[_Pair] = []
        self._navigating = False
        self._connected = False
        self._build_gen = 0
        self._workers: list[Any] = []
        self._internal_change = False
        # Showing/hiding layers makes napari refresh extents, which can emit
        # dims/camera events synchronously; ignore those while we swap.
        self._swapping = False

        self._pause_timer = QTimer()
        self._pause_timer.setSingleShot(True)
        self._pause_timer.timeout.connect(self._on_pause)
        # Safety net: never leave a full-res layer at zero opacity if its
        # "loaded" event is somehow missed.
        self._settle_timer = QTimer()
        self._settle_timer.setSingleShot(True)
        self._settle_timer.timeout.connect(self._finish_all_settling)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    @property
    def companion_names(self) -> list[str]:
        return [p.companion.name for p in self._pairs]

    def attach(self, layers: Sequence[Any]) -> int:
        """Build companions for ``layers`` (multiscale ones only).

        Returns the number of companions created.
        """
        self.detach()
        if not self.enabled:
            return 0
        for layer in layers:
            try:
                companion = self._make_companion(layer)
            except Exception as exc:  # never break data loading over this
                logger.warning("low-res companion for %r failed: %s", layer.name, exc)
                companion = None
            if companion is not None:
                self._pairs.append(_Pair(layer, companion))
        if self._pairs:
            self._connect()
        return len(self._pairs)

    def detach(self) -> None:
        """Restore every full-res layer and remove all companions."""
        self._build_gen += 1  # discard in-flight RAM loads
        self._pause_timer.stop()
        self._settle_timer.stop()
        self._disconnect()
        pairs, self._pairs = self._pairs, []
        for pair in pairs:
            self._restore_parent_now(pair)
            self._remove_layer(pair.companion)
        self._navigating = False

    def set_enabled(self, enabled: bool, layers: Sequence[Any] = ()) -> None:
        """Turn the feature on (building companions for ``layers``) or off."""
        self.enabled = bool(enabled)
        if self.enabled:
            self.attach(layers)
        else:
            self.detach()

    def sync_companions(self) -> None:
        """Copy translate (shift) and display settings to the companions."""
        for pair in self._pairs:
            self._sync(pair)

    # ------------------------------------------------------------------ #
    # Companion construction
    # ------------------------------------------------------------------ #

    def _make_companion(self, parent: Any) -> Any | None:
        levels = _levels(parent.data)
        if levels is None or len(levels) < 2 or not getattr(parent, "multiscale", False):
            return None
        shapes = [tuple(lvl.shape) for lvl in levels]
        level = choose_level(shapes, self.max_pixels)
        if level == 0:
            return None  # finest level is already small; nothing to gain

        coarse = levels[level]
        ndim = min(3, len(parent.scale))
        full = shapes[0][-ndim:]
        small = shapes[level][-ndim:]
        pscale = tuple(parent.scale)[-ndim:]
        # Same placement napari uses for a coarse pyramid level (scaled, no
        # half-pixel offset), so the swap does not make the image jump.
        scale = tuple(pscale[d] * full[d] / small[d] for d in range(ndim))

        name = parent.name + COMPANION_SUFFIX
        if name in self.viewer.layers:
            self._remove_layer(self.viewer.layers[name])

        self._internal_change = True
        try:
            companion = self.viewer.add_image(
                coarse,
                name=name,
                scale=scale,
                translate=tuple(parent.translate)[-ndim:],
                colormap=parent.colormap,
                blending=parent.blending,
                contrast_limits=parent.contrast_limits,
                gamma=parent.gamma,
                opacity=parent.opacity,
                multiscale=False,
                visible=False,
            )
        finally:
            self._internal_change = False
        companion.metadata["shifter_lowres_parent"] = parent.name
        logger.info(
            "low-res companion for %r: level %d of %d, shape %s",
            parent.name, level, len(levels) - 1, tuple(small),
        )
        self._load_into_ram(companion, coarse)
        return companion

    def _load_into_ram(self, companion: Any, arr: Any) -> None:
        nbytes = getattr(arr, "nbytes", None)
        if nbytes is not None and nbytes > self.ram_budget_bytes:
            logger.info(
                "low-res companion %r kept on disk (%.0f MiB > %.0f MiB budget)",
                companion.name, nbytes / 2**20, self.ram_budget_bytes / 2**20,
            )
            return
        gen = self._build_gen
        t0 = time.perf_counter()

        def _done(mem: np.ndarray) -> None:
            if gen != self._build_gen or companion not in self._live_companions():
                return
            companion.data = mem
            logger.info(
                "low-res companion %r loaded into RAM (%.0f MiB) in %.1f s",
                companion.name, mem.nbytes / 2**20, time.perf_counter() - t0,
            )

        try:
            from napari.qt.threading import create_worker
        except Exception:
            return  # stay lazy; still correct, just reads from disk
        worker = create_worker(np.asarray, arr)
        worker.returned.connect(_done)
        worker.errored.connect(
            lambda exc: logger.warning(
                "low-res companion %r RAM load failed: %s", companion.name, exc
            )
        )
        self._workers.append(worker)
        worker.finished.connect(
            lambda w=worker: self._workers.remove(w) if w in self._workers else None
        )
        worker.start()

    def _live_companions(self) -> list[Any]:
        return [p.companion for p in self._pairs]

    # ------------------------------------------------------------------ #
    # Event wiring
    # ------------------------------------------------------------------ #

    def _connect(self) -> None:
        if self._connected:
            return
        self.viewer.dims.events.current_step.connect(self._on_interact)
        camera = _camera(self.viewer)
        camera.events.zoom.connect(self._on_interact)
        camera.events.center.connect(self._on_interact)
        self.viewer.layers.events.removed.connect(self._on_layer_removed)
        self._connected = True

    def _disconnect(self) -> None:
        if not self._connected:
            return
        camera = _camera(self.viewer)
        for emitter in (
            self.viewer.dims.events.current_step,
            camera.events.zoom,
            camera.events.center,
        ):
            try:
                emitter.disconnect(self._on_interact)
            except Exception:
                pass
        try:
            self.viewer.layers.events.removed.disconnect(self._on_layer_removed)
        except Exception:
            pass
        for pair in self._pairs:
            self._disconnect_loaded(pair)
        self._connected = False

    def _on_layer_removed(self, event: Any = None) -> None:
        if self._internal_change:
            return
        removed = getattr(event, "value", None)
        for pair in list(self._pairs):
            if removed is pair.parent:
                self._pairs.remove(pair)
                self._disconnect_loaded(pair)
                self._remove_layer(pair.companion)
            elif removed is pair.companion:
                self._pairs.remove(pair)
                self._restore_parent_now(pair)
        if not self._pairs:
            self._disconnect()
            self._navigating = False

    # ------------------------------------------------------------------ #
    # Swapping
    # ------------------------------------------------------------------ #

    def _on_interact(self, event: Any = None) -> None:
        if self._swapping or not self._pairs or self.viewer.dims.ndisplay == 3:
            return
        if not self._navigating:
            self._navigating = True
            self._settle_timer.stop()
            self._swapping = True
            try:
                for pair in self._pairs:
                    if pair.settling:
                        # Full-res was coming back but the user moved again:
                        # hide it again, keeping the remembered visibility.
                        self._disconnect_loaded(pair)
                        pair.settling = False
                        self._set_opacity(pair.parent, pair.opacity)
                    elif not pair.hidden:
                        # Only a layer in the user's own state tells us what
                        # to restore later.
                        pair.was_visible = bool(pair.parent.visible)
                        pair.opacity = float(pair.parent.opacity)
                    self._sync(pair)
                    pair.companion.visible = pair.was_visible
                    pair.hidden = True
                    pair.parent.visible = False
            finally:
                self._swapping = False
        self._pause_timer.start(self.pause_ms)

    def _on_pause(self) -> None:
        self._navigating = False
        use_async = _async_enabled()
        self._swapping = True
        try:
            for pair in self._pairs:
                pair.hidden = False
                if not pair.was_visible:
                    pair.companion.visible = False
                    continue
                if not use_async:
                    # Synchronous slicing: showing the parent blocks until its
                    # full-resolution data is in, so swap straight away.
                    pair.parent.visible = True
                    pair.companion.visible = False
                    continue
                # Asynchronous: keep the companion up and the parent
                # transparent until its new slice has actually arrived.
                pair.settling = True
                self._set_opacity(pair.parent, 0.0)
                pair.parent.events.loaded.connect(self._on_parent_loaded)
                pair.parent.visible = True
        finally:
            self._swapping = False
        # Check after all parents were shown: a slice may already be done.
        for pair in self._pairs:
            if pair.settling and pair.parent.loaded:
                self._finish_settling(pair)
        if any(p.settling for p in self._pairs):
            self._settle_timer.start(self.SETTLE_TIMEOUT_MS)

    def _on_parent_loaded(self, event: Any = None) -> None:
        source = getattr(event, "source", None)
        for pair in self._pairs:
            if pair.settling and (source is None or source is pair.parent):
                if pair.parent.loaded:
                    self._finish_settling(pair)
        if not any(p.settling for p in self._pairs):
            self._settle_timer.stop()

    def _finish_settling(self, pair: _Pair) -> None:
        self._disconnect_loaded(pair)
        pair.settling = False
        self._set_opacity(pair.parent, pair.opacity)
        pair.companion.visible = False

    def _finish_all_settling(self) -> None:
        for pair in self._pairs:
            if pair.settling:
                self._finish_settling(pair)

    def _restore_parent_now(self, pair: _Pair) -> None:
        """Put a parent back exactly as the user left it."""
        self._disconnect_loaded(pair)
        if pair.settling or pair.hidden:
            self._set_opacity(pair.parent, pair.opacity)
            try:
                pair.parent.visible = pair.was_visible
            except Exception:
                pass
        pair.settling = False
        pair.hidden = False

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _sync(self, pair: _Pair) -> None:
        parent, companion = pair.parent, pair.companion
        for prop in _SYNCED_PROPS:
            try:
                value = pair.opacity if prop == "opacity" else getattr(parent, prop)
                setattr(companion, prop, value)
            except Exception:
                pass
        companion.translate = tuple(parent.translate)[-companion.ndim:]

    @staticmethod
    def _set_opacity(layer: Any, value: float) -> None:
        try:
            layer.opacity = value
        except Exception:
            pass

    def _disconnect_loaded(self, pair: _Pair) -> None:
        try:
            pair.parent.events.loaded.disconnect(self._on_parent_loaded)
        except Exception:
            pass

    def _remove_layer(self, layer: Any) -> None:
        self._internal_change = True
        try:
            if layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        except Exception:
            pass
        finally:
            self._internal_change = False
