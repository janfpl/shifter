"""Napari-based chromatic shift correction for light sheet microscopy."""

__version__ = "1.0.0"

# Must run before anything imports dask.array (which imports CuPy): a malformed
# CUDA_PATH would otherwise crash CuPy's import and abort startup.
try:
    from shifter._cuda_env import sanitize_cuda_env as _sanitize_cuda_env

    _sanitize_cuda_env()
except Exception:  # pragma: no cover - never block import on this
    pass
