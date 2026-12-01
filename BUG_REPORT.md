# Shifter bug report

Reviewed at commit `e92d4d0` (2026-11-17). I read the whole package and ran the
suspect paths on synthetic data. Each finding says whether it was reproduced by
running the code or found by reading it.

**Not covered:** the napari GUI was not launched (no display here), no GPU/CuPy
path was run, and the Windows `.bat` launchers and CUDA detection were read but
not executed.

**What held up:** the core shift/export maths is correct. A randomised test of
full-volume and ROI export (H5 and BigTIFF, random shifts, odd shapes, slab
sizes 1–8, 2/4/8 and non-divisible pyramid ladders) matched a reference
implementation in every trial, including the streaming pyramids. All six
algorithms recover a known shift with the right sign on a well-structured cube.

## Summary

| # | Severity | Finding | Verified |
|---|----------|---------|----------|
| 1 | High | MI (Brent) skips refinement on thin ROIs, including the default one, and returns a shift up to 2 voxels off with high confidence | Run |
| 2 | High | Phase Cross-Correlation confidence is always ~0 on the CPU path | Run |
| 3 | Medium | Confidence scores do not flag unrelated or empty channels (ZNCC never can) | Run |
| 4 | Medium | BigTIFF loading needs `zarr`, which is not a declared dependency | Run |
| 5 | Medium | GUI file list includes the `*_bdv.h5` companion header, so the default load fails | Run (scan), read (GUI) |
| 6 | Medium | Test suite: 6 errors and 1 failure under pytest | Run |
| 7 | Low | Export confirmation dialog reports zero padding on the wrong side | Read |
| 8 | Low | Cancelled export leaves truncated files plus "success" metadata (currently unreachable) | Run |
| 9 | Low | Exporting H5 full-volume into the input folder fails with a raw traceback after an "overwrite?" prompt | Run |
| 10 | Low | GUI export overwrites the registration performance log | Read |
| 11 | Low | Smaller issues (empty ROI, file-table truncation, header edge cases) | Read |

---

## 1. MI (Brent) returns the unrefined coarse shift on thin ROIs — High

`shifter/registration/mutual_information_brent.py:102`

`_neg_mi_continuous` rejects any overlap with an axis shorter than 3 voxels
(`if any(d < 3 ...): return _INVALID`), because it trims a one-voxel border for
interpolation. The default registration ROI, in both the GUI ("Add registration
ROI") and headless mode, is 2 voxels tall in Y. With that ROI every Brent
evaluation is invalid, so the refinement does nothing and the result is the
coarse-grid seed, which is only accurate to the coarse step (5 voxels, so up to
±2 off). Line 193 then papers over it by reporting the best coarse MI, so the
confidence still looks excellent.

Reproduced with a 200 × 2 × 256 (Z, Y, X) ROI, true Z shift +13, search Z=90, XY=0:

| Algorithm | Z found | Confidence |
|---|---|---|
| Mutual Information | +13 | 1.00 |
| **Mutual Information (Brent)** | **+15** | **0.99** |
| ZNCC | +13 | 0.96 |
| deedsBCV (MIND-SSC) | +13 | 0.95 |
| deedsBCV (MIND-SSC, Brent) | +13 | 0.95 |

Any ROI with Y or X below 3 voxels (or Z, after overlap) is affected. Headless
mode is hard-wired to grid MI, so this is a GUI problem in practice.

**Fix direction:** skip the border trim and interpolation on axes that are not
being searched (range 0) or are too thin, or fall back to an integer fine scan
on those ROIs. At minimum, do not report a high confidence when refinement
never produced a valid evaluation.

## 2. Phase Cross-Correlation confidence is always ~0 — High

`shifter/registration/phase_correlation.py:97-98`

```python
raw = float(phasediff) if phasediff is not None else float(error)
confidence = max(0.0, min(1.0, abs(raw)))
```

`skimage.registration.phase_cross_correlation` returns `phasediff`, the global
phase difference, which is ~0 for real non-negative images. It is never `None`,
so the `error` fallback is dead and confidence is `|~0|`.

Reproduced: a correct recovery of (z, y, x) = (+7, −3, +4) reports
`confidence=0.000, raw=3.5e-17`, with both `normalization="phase"` and `None`.
In the GUI every phase-correlation result therefore shows as low confidence and
triggers the "all channels have low confidence" warning, however good the fit.

The masked-search and GPU paths (lines 188, 255) use the correlation peak
instead, so the same data scores differently depending on which path ran. With
`normalization=None` that peak is unnormalised, so it is not a 0–1 value
either (read, not run).

**Fix direction:** derive confidence from one normalised quantity on all three
paths, e.g. the normalised correlation peak, or `1 − error` from skimage.

## 3. Confidence does not flag unrelated or empty channels — Medium

Two volumes of independent noise (no shared structure at all), default ROI
shape 200 × 2 × 512, search Z=90. "Warned" means the app's own checks fire
(confidence < 0.4, or shift at the search limit):

| Algorithm | Shifts found (6 trials) | Confidence | Warned |
|---|---|---|---|
| Mutual Information | ±90 ×5, −86 | 0.55–0.65 | 5 of 6 (via the limit check only) |
| ZNCC | −49, +28, +12, +21, +15, −49 | 0.50 every time | 0 of 6 |
| deedsBCV (MIND-SSC) | +30, +65, −24, +89, −27, +7 | 0.36–0.48 | 3 of 6 |

Two separate causes:

- **ZNCC** (`cross_correlation.py:181, 226, 293`) maps the score with
  `(zncc + 1) / 2`, so zero correlation is 0.50. The < 0.4 warning can only
  fire for anti-correlated data (ZNCC below −0.2).
- **MI** (`mutual_information.py:136-170`) computes each candidate on its own
  overlap region. Histogram MI is biased upward as the sample shrinks, so with
  no real signal the largest shifts win. Confidence is `(peak − median) /
  (max − min)`, which stays around 0.6. The −86 case slipped past both checks.

Headless mode applies and exports these shifts unprompted, so a dim or empty
channel can be shifted by tens of planes with nothing but a "confidence 0.50"
line. On data with real structure, MI held up well down to low SNR in my tests;
this is about the no-signal case.

**Fix direction:** map ZNCC confidence from the raw peak (e.g. `max(0, zncc)`),
and for MI either normalise for overlap size or compare the peak against the
spread of the other candidates.

## 4. BigTIFF loading requires `zarr`, which is not declared — Medium

`shifter/data_loader.py:52-53`, `pyproject.toml`

`BigTIFFLoader` uses `tifffile.imread(..., aszarr=True)` and `da.from_zarr`.
Both need the `zarr` package. It is not in `pyproject.toml`, and napari only
lists it under optional extras. In an environment built from the README
instructions, loading any `.tif` fails:

```
ModuleNotFoundError: No module named 'zarr'
```

Reproduced here; after `pip install zarr` (3.4.2, tifffile 2026.11.12) loading
and both TIFF export paths work and produce correct output.

**Fix:** add `zarr` to `dependencies`.

## 5. GUI lists the `*_bdv.h5` header as a channel — Medium

`shifter/widget.py:1134`, `shifter/h5_utils.py:380`

`scan_h5_files` returns every `.h5` not starting with `main`, which includes the
BigDataViewer companion header. Headless mode filters headers out
(`headless.find_channel_files`); the GUI does not. Confirmed that
`scan_h5_files` returns `['acq_bdv.h5', 'ch0.lux.h5', 'ch1.lux.h5']` and that
`H5Loader` rejects the header with "not a flat Luxendo H5 file (missing 'Data'
dataset)".

In the GUI the header row is ticked by default, sorts first (so it is also the
default reference and the file used for the voxel-size autofill), and "Load
Data" fails until the user unticks it. The README says these headers are
skipped.

**Fix:** have the GUI use the same filter as headless mode, or move the filter
into `scan_h5_files`.

## 6. Test suite does not pass under pytest — Medium

`python -m pytest` gives `104 passed, 1 failed, 6 errors` (numba installed).

- **6 errors, `shifter/tests/test_h5.py`:** the file is a script meant for
  `python -m shifter.tests.test_h5`. Its `test_*` functions take plain
  arguments (`files`, `ref_data`) that pytest treats as missing fixtures, so
  the H5 export and pyramid checks never run in CI-style runs. One that does
  run, `test_scan_ignores_main`, returns a bool instead of asserting, so it
  cannot fail.
- **1 failure, `shifter/tests/test_mi_brent.py:126`:** asserts Brent is faster
  than grid MI by wall clock. Here Brent took 0.78 s against 0.70 s. With numba
  the grid search is parallel and Brent is not, so this depends on the machine
  and will be flaky. It also contradicts the README's "roughly 5–8× faster"
  claim on small ROIs.

## 7. Export dialog reports zero padding on the wrong side — Low

`shifter/widget.py:2190`

```python
side = "end" if axis > 0 else "start"
```

A positive shift moves data toward higher indices, so the vacated, zero-filled
voxels are at the **start** (`utils.apply_integer_shift` writes
`result[shift:] = arr[:n-shift]`). The confirmation dialog says the opposite
for every non-zero shift. The exported data is right; only the text is wrong.

## 8. Cancelled export leaves truncated files and success metadata — Low

`shifter/export_engine.py:419, 493, 747, 774` and the loops in `run_export` /
`run_export_h5`

On cancel, the per-channel function returns mid-file, but the caller carries on:
it opens every remaining channel (creating empty outputs), writes companion
headers, and saves `correction_metadata.json` with the full expected
`bytes_written`. Reproduced: cancelling after the first slabs left
`ch0.lux.h5` with 8 of 20 planes and no `metadata` dataset, `ch1.lux.h5` all
zeros, and a metadata file claiming a complete export. For full-volume H5 these
keep the original filenames, so they look like finished data.

Currently unreachable: `ExportWorker.cancel()` (`widget.py:141`) is never
called and there is no cancel button. It becomes a real problem the moment one
is added. Related: there is no way to stop a long export from the GUI, and in
headless mode Ctrl+C aborts the whole batch and leaves the partial
`_shifted` folder behind.

## 9. H5 full-volume export into the input folder — Low

`shifter/widget.py:2132-2166`

Full-volume H5 export keeps the original filenames, so choosing the input
folder as output makes the targets the open source files. The GUI asks
"these files already exist and will be overwritten — continue?" and then the
export dies with a raw traceback: `OSError: ... unable to truncate a file which
is already open`. Reproduced; the source files were intact afterwards, so no
data is lost. The fix is a check that the output folder differs from the input
folder before prompting.

## 10. GUI export wipes the registration performance log — Low

`shifter/perf_logger.py:112`, `shifter/widget.py:146, 249`

`setup_perf_log` opens `performance_log.txt` with mode `"w"`. Registration
writes its log to the output folder if one is selected; the export then
truncates the same file. The README says the registration memory snapshot is
recorded there, but after an export it is gone. Headless mode sets the log up
once, so it keeps both.

## 11. Smaller issues — Low (read only)

- **Empty ROI is not rejected.** `widget._get_roi_bounds` clips to the volume,
  but a rectangle wholly outside it (or under one pixel) gives a zero-width
  ROI. With XY search range 0 the "ROI too small" check (`widget.py:1579`)
  passes, and registration or ROI export proceeds on an empty array.
- **File table silently truncates.** `widget.py:1175` shows only the first
  `MAX_CHANNELS` (6) files with no message. Combined with finding 5, the header
  file can take one of the six slots.
- **Reference falls back silently.** If the row marked as reference is
  unticked, channel 0 becomes the reference without a warning
  (`widget.py:1308-1318`).
- **Verbatim companion headers assume all channels were exported.** With
  pyramids on, `.ims` / `_bdv.h5` are copied unchanged, so if only some
  channels were loaded the links to the others dangle.
- **Pyramid levels skipped for being too small still appear in ROI headers.**
  `StreamingPyramidWriter` skips a level whose output would have a zero
  dimension, but `rebuild_ims_header` still links to it.
- **Stale and dead code:** the first mask loop in
  `phase_correlation._register_cpu_masked` (lines 141-157) is computed and then
  discarded; `preview_engine.generate_preview`, `registration/downsampling.py`
  and `ortho_viewer.py` are unused; the `export_channel_h5` docstring still
  describes the old reread-per-level pyramid pass.
