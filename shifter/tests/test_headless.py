"""Tests for headless batch processing (``python -m shifter.headless``).

Builds a synthetic Luxendo folder where the *second* channel is the brightest
and the other two are dimmer, shifted copies of it, then checks that headless
mode picks the brightest channel as reference, recovers the shifts, and writes
aligned ``.lux.h5`` output into a new sibling ``*_shifted`` folder.

Runnable via pytest, or standalone::

    python -m shifter.tests.test_headless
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
from shifter.tests.test_h5 import _apply_shift, _create_h5_file, _make_blob_volume

# Channel 1 is the brightest; 0 and 2 are dimmer and shifted relative to it.
SHIFTS = {0: (3, 1, -1), 2: (-4, -1, 1)}  # applied (Z, Y, X)
SCALES = {0: 0.5, 1: 1.0, 2: 0.3}


def _make_dataset(folder: Path, shifts: dict = SHIFTS) -> np.ndarray:
    folder.mkdir(parents=True)
    ref = _make_blob_volume(np.random.default_rng(7))
    for ch, scale in SCALES.items():
        data = (ref.astype(np.float64) * scale).astype(np.uint16)
        if ch in shifts:
            data = _apply_shift(data, shifts[ch])
        _create_h5_file(folder / f"ch{ch}.lux.h5", data, ch)
    return ref


def test_parse_folder_list(tmp_path: Path = None) -> None:
    base = Path("/base")
    text = '# comment\nA, "B"\n\n  /abs/C ,\nD\n'
    got = headless.parse_folder_list(text, base)
    assert got == [base / "A", base / "B", Path("/abs/C"), base / "D"], got


def test_expand_inputs_comma_list() -> None:
    got = headless.expand_inputs(["/nope/a, /nope/b"])
    assert got == [Path("/nope/a"), Path("/nope/b")], got


def test_auto_roi() -> None:
    assert headless.auto_roi((200, 100, 50)) == (0, 200, 49, 51, 0, 50)
    assert headless.auto_roi((200, 1, 50)) == (0, 200, 0, 1, 0, 50)


def test_output_folder_unique(tmp_path: Path = None) -> None:
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "sample1"
        src.mkdir()
        when = datetime(2026, 9, 28, 14, 30)
        first = headless.output_folder_for(src, when)
        assert first.name == "sample1_092826_1430_shifted"
        first.mkdir()
        assert headless.output_folder_for(src, when).name == "sample1_092826_1430_shifted_2"


def test_process_folder_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "sample1"
        ref = _make_dataset(src)

        # Test volume is 100 planes deep, so the Z search range must stay < 50;
        # a taller Y slab keeps MI well-conditioned on synthetic blobs.
        out = headless.process_folder(
            src, search_xy=3, search_z=8, roi_y=64, use_gpu=False
        )

        assert out.parent == src.parent
        assert out.name.startswith("sample1_") and out.name.endswith("_shifted")
        assert sorted(p.name for p in out.glob("*.lux.h5")) == [
            "ch0.lux.h5", "ch1.lux.h5", "ch2.lux.h5"
        ]

        meta = json.loads((out / "correction_metadata.json").read_text())
        reg = meta["headless_registration"]
        assert int(np.argmax(reg["channel_mean_intensity"])) == 1
        assert reg["source_folder"] == str(src.resolve())

        # Corrected channels line up with the reference in the interior.
        m = 12
        inner = (slice(m, -m),) * 3
        for ch, scale in SCALES.items():
            with h5py.File(out / f"ch{ch}.lux.h5", "r") as f:
                got = f["Data"][inner]
            expected = (ref.astype(np.float64) * scale).astype(np.uint16)[inner]
            assert np.array_equal(got, expected), f"ch{ch} not aligned"


def test_default_xy_range_is_zero_z_only() -> None:
    assert headless.DEFAULT_SEARCH_XY == 0
    z_only = {ch: (dz, 0, 0) for ch, (dz, _, _) in SHIFTS.items()}
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "sample1"
        ref = _make_dataset(src, z_only)

        out = headless.process_folder(
            src, search_xy=0, search_z=8, roi_y=64, use_gpu=False
        )

        results = json.loads((out / "correction_metadata.json").read_text())[
            "headless_registration"]["results"]
        for r in results:
            assert r["shift_x"] == 0 and r["shift_y"] == 0, r
            # A range of 0 is "not searched", never "hit the search limit".
            assert "XY shift at search limit" not in r["warnings"], r

        m = 12
        inner = (slice(m, -m),) * 3
        for ch, scale in SCALES.items():
            with h5py.File(out / f"ch{ch}.lux.h5", "r") as f:
                got = f["Data"][inner]
            expected = (ref.astype(np.float64) * scale).astype(np.uint16)[inner]
            assert np.array_equal(got, expected), f"ch{ch} not aligned"


def test_main_batch_continues_after_failure() -> None:
    with tempfile.TemporaryDirectory() as d:
        good = Path(d) / "good"
        _make_dataset(good)
        listing = Path(d) / "folders.txt"
        listing.write_text("missing_folder, good\n")
        rc = headless.main(
            [str(listing), "--xy-range", "3", "--z-range", "8", "--roi-y", "64"]
        )
        assert rc == 1  # one folder failed
        assert len(list(Path(d).glob("good_*_shifted"))) == 1


def test_parse_shift_specs() -> None:
    got = headless.parse_shift_specs(["1:0,0,-12; 2:+1,-2,5", "3:0,0,1"])
    assert got == {1: (0, 0, -12), 2: (1, -2, 5), 3: (0, 0, 1)}, got
    for bad in (["1:0,0"], ["x:0,0,0"], ["1:0,0,1 1:0,0,2"]):
        try:
            headless.parse_shift_specs(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_expand_inputs_stdin() -> None:
    import io
    old_stdin = sys.stdin
    sys.stdin = io.StringIO("/nope/a\n/nope/b, /nope/c\n")
    try:
        got = headless.expand_inputs(["-"])
    finally:
        sys.stdin = old_stdin
    assert got == [Path("/nope/a"), Path("/nope/b"), Path("/nope/c")], got


def _fixed_correction(shifts: dict) -> list[str]:
    """--shift values (X,Y,Z) that undo the applied (Z,Y,X) *shifts*."""
    return [f"{ch}:{-dx},{-dy},{-dz}" for ch, (dz, dy, dx) in shifts.items()]


def test_fixed_shifts_applied_to_every_folder() -> None:
    with tempfile.TemporaryDirectory() as d:
        refs = {}
        for name in ("s1", "s2"):
            refs[name] = _make_dataset(Path(d) / name)
        listing = Path(d) / "folders.txt"
        listing.write_text("s1\ns2\n")
        rc = headless.main([str(listing), "--shift", "; ".join(_fixed_correction(SHIFTS))])
        assert rc == 0

        m = 12
        inner = (slice(m, -m),) * 3
        for name, ref in refs.items():
            (out,) = Path(d).glob(f"{name}_*_shifted")
            reg = json.loads((out / "correction_metadata.json").read_text())[
                "headless_registration"]
            assert "fixed" in reg["algorithm"], reg
            assert [r["channel_index"] for r in reg["fixed_shifts"]] == [0, 1, 2]
            for ch, scale in SCALES.items():
                with h5py.File(out / f"ch{ch}.lux.h5", "r") as f:
                    got = f["Data"][inner]
                expected = (ref.astype(np.float64) * scale).astype(np.uint16)[inner]
                assert np.array_equal(got, expected), f"{name} ch{ch} not aligned"


def test_fixed_shift_channel_out_of_range_fails() -> None:
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "s1"
        _make_dataset(src)
        try:
            headless.process_folder(src, fixed_shifts={5: (0, 0, 1)})
        except ValueError as exc:
            assert "only 3 channels" in str(exc), exc
        else:
            raise AssertionError("out-of-range channel accepted")
        assert list(Path(d).glob("*_shifted")) == []


def test_single_channel_folder_is_skipped() -> None:
    with tempfile.TemporaryDirectory() as d:
        single = Path(d) / "single"
        single.mkdir()
        _create_h5_file(single / "ch0.lux.h5", _make_blob_volume(np.random.default_rng(1)), 0)
        assert headless.main([str(single)]) == 0
        assert list(Path(d).glob("*_shifted")) == []



def test_shift_with_raw_mode_is_rejected() -> None:
    try:
        headless.main(["somewhere", "--mode", "raw", "--shift", "1:0,0,1"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("--shift with --mode raw accepted")


def test_shift_skips_raw_experiment_in_auto_mode() -> None:
    with tempfile.TemporaryDirectory() as d:
        exp = Path(d) / "experiment"
        (exp / "raw" / "stack_1_channel_0-561_obj_left").mkdir(parents=True)
        assert headless.main([str(exp), "--shift", "1:0,0,1"]) == 0
        assert not (exp / "landmarks.lmvx.json").exists()
        assert list(Path(d).glob("*_shifted")) == []


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {exc!r}")
    sys.exit(1 if failed else 0)
