"""Tests for the early CUDA environment-variable repair."""

from __future__ import annotations

from shifter._cuda_env import sanitize_cuda_env


def _toolkit(tmp_path, name="v12.6"):
    root = tmp_path / name
    (root / "bin").mkdir(parents=True)
    return str(root)


def test_trailing_space_is_stripped(tmp_path):
    root = _toolkit(tmp_path)
    env = {"CUDA_PATH": root + " ", "CUDA_PATH_V12_6": root + " "}
    changes = sanitize_cuda_env(env, platform="win32")
    assert env == {"CUDA_PATH": root, "CUDA_PATH_V12_6": root}
    assert len(changes) == 2


def test_quotes_and_bin_suffix(tmp_path):
    root = _toolkit(tmp_path)
    env = {"CUDA_PATH": f'"{root}/bin" '}
    sanitize_cuda_env(env, platform="win32")
    assert env["CUDA_PATH"] == root


def test_missing_path_falls_back_to_versioned_var(tmp_path):
    root = _toolkit(tmp_path)
    env = {"CUDA_PATH": str(tmp_path / "gone"), "CUDA_PATH_V12_6": root}
    sanitize_cuda_env(env, platform="win32")
    assert env["CUDA_PATH"] == root


def test_missing_path_without_alternative_is_removed(tmp_path):
    env = {"CUDA_PATH": str(tmp_path / "gone")}
    sanitize_cuda_env(env, platform="win32")
    assert "CUDA_PATH" not in env


def test_valid_env_untouched(tmp_path):
    root = _toolkit(tmp_path)
    env = {"CUDA_PATH": root}
    assert sanitize_cuda_env(env, platform="win32") == []
    assert env == {"CUDA_PATH": root}


def test_noop_off_windows(tmp_path):
    env = {"CUDA_PATH": str(tmp_path / "gone ")}
    assert sanitize_cuda_env(env, platform="linux") == []
    assert env == {"CUDA_PATH": str(tmp_path / "gone ")}


def test_space_before_separator_is_removed(tmp_path):
    root = _toolkit(tmp_path)
    env = {"CUDA_PATH": root + " /"}
    sanitize_cuda_env(env, platform="win32")
    assert env["CUDA_PATH"] == root


def test_path_entries_with_stray_space_are_cleaned():
    good = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"
    bad = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6 \bin"
    other = r"C:\Windows\system32\ "
    env = {"Path": ";".join([other, bad, good + "\\"])}
    changes = sanitize_cuda_env(env, platform="win32")
    # Only the CUDA entry with a stray space changes; others are untouched.
    assert env["Path"] == ";".join([other, good, good + "\\"])
    assert len(changes) == 1
