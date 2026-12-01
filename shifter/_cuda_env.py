"""Repair malformed CUDA environment variables before CuPy is imported.

CuPy runs ``os.add_dll_directory(%CUDA_PATH%\\bin)`` at import time on
Windows and raises ``FileNotFoundError`` if that directory does not exist.
Because ``dask.array`` imports CuPy whenever it is installed, a broken
``CUDA_PATH`` would otherwise crash the whole application on startup — even
before the GPU probe in :mod:`shifter.registration.gpu_utils` gets a chance to
fall back to the CPU.

Common causes seen in the wild:

* a trailing space or surrounding quotes (``"...\\CUDA\\v12.6 "``) from editing
  the variable by hand in the Windows environment-variable dialog;
* pointing at ``<root>\\bin`` instead of the toolkit root;
* a stale value left behind after uninstalling / upgrading the toolkit.

This module deliberately imports nothing heavy so it can run first.
"""

from __future__ import annotations

import logging
import os
import re as _re
import sys
from collections.abc import MutableMapping
from pathlib import Path

logger = logging.getLogger(__name__)

_CUDA_DIR_RE = _re.compile(r"cuda", _re.IGNORECASE)
# Whitespace at either end of a value or right before a path separator.
_STRAY_SPACE_RE = _re.compile(r"^\s|\s$|\s(?=[\\/])")


def _clean(value: str) -> str:
    """Strip quotes and stray whitespace from a path-like *value*.

    Removes surrounding whitespace / quotes and whitespace at the end of any
    path component (``...\\v12.6 \\bin`` -> ``...\\v12.6\\bin``). Windows
    ignores such trailing spaces when *resolving* paths, so ``isdir`` and
    ``where nvcc`` succeed, but ``os.add_dll_directory`` does not — which is
    exactly how CuPy ends up crashing.
    """
    prev = None
    while prev != value:
        prev = value
        value = value.strip().strip('"').strip("'")
    value = _re.sub(r"\s+(?=[\\/])", "", value)
    if len(value) > 3:  # keep "C:\\" intact, drop other trailing separators
        value = value.rstrip("\\/")
    return value


def _to_root(value: str) -> str:
    """Normalise *value* to a toolkit root (drop trailing ``bin``/``bin\\x64``)."""
    path = Path(value)
    parts = [p.lower() for p in path.parts]
    if len(parts) >= 2 and parts[-1] == "x64" and parts[-2] in ("bin", "lib"):
        path = path.parent.parent
    elif parts and parts[-1] == "bin":
        path = path.parent
    return str(path)


def _valid_root(value: str) -> bool:
    return bool(value) and os.path.isdir(os.path.join(value, "bin"))


def sanitize_cuda_env(
    environ: MutableMapping[str, str] | None = None,
    platform: str | None = None,
) -> list[str]:
    """Fix or remove broken CUDA variables in *environ* (default ``os.environ``).

    * Every ``CUDA_PATH``, ``CUDA_PATH_V*`` and ``CUDA_HOME`` value has
      whitespace / quotes stripped and a trailing ``bin`` component removed.
    * If ``CUDA_PATH`` still does not point at a directory containing ``bin``,
      it is replaced by the first valid ``CUDA_HOME`` / ``CUDA_PATH_V*`` value,
      or removed so CuPy falls back to its own lookup instead of crashing.

    Only acts on Windows. Returns human-readable descriptions of the changes.
    """
    if (platform or sys.platform) != "win32":
        return []
    env = os.environ if environ is None else environ
    changes: list[str] = []

    keys = [k for k in env if k.upper() == "CUDA_HOME" or k.upper().startswith("CUDA_PATH")]
    for key in keys:
        original = env[key]
        fixed = _to_root(_clean(original))
        if fixed != original and _valid_root(fixed):
            env[key] = fixed
            changes.append(f"{key}: {original!r} -> {fixed!r}")

    current = env.get("CUDA_PATH")
    if current is not None and not _valid_root(current):
        alternatives = [env.get("CUDA_HOME", "")] + [
            env[k] for k in sorted(env, reverse=True) if k.upper().startswith("CUDA_PATH_V")
        ]
        replacement = next((_to_root(_clean(a)) for a in alternatives if a and _valid_root(_to_root(_clean(a)))), None)
        if replacement:
            env["CUDA_PATH"] = replacement
            changes.append(f"CUDA_PATH: {current!r} (missing) -> {replacement!r}")
        else:
            del env["CUDA_PATH"]
            changes.append(f"CUDA_PATH: {current!r} does not exist; unset for this process")

    # CuPy also derives the toolkit root from where it finds nvrtc / nvcc on
    # PATH, so clean CUDA entries there too (only ones with a stray space).
    path_key = next((k for k in env if k.upper() == "PATH"), None)
    if path_key:
        entries = env[path_key].split(";")
        cleaned = [
            _clean(e) if _CUDA_DIR_RE.search(e) and _STRAY_SPACE_RE.search(e) else e
            for e in entries
        ]
        fixed_entries = [f"{a!r} -> {b!r}" for a, b in zip(entries, cleaned) if a != b]
        if fixed_entries:
            env[path_key] = ";".join(cleaned)
            changes.extend(f"PATH entry {f}" for f in fixed_entries)

    for change in changes:
        logger.warning(
            "Repaired CUDA environment variable for this run (fix it permanently "
            "in Windows settings, `conda env config vars list`, or "
            "%%CONDA_PREFIX%%\\etc\\conda\\activate.d): %s", change,
        )
    return changes
