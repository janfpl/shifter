@echo off
setlocal

rem ================================================================
rem  Headless shifter: register and export Luxendo .lux.h5 folders
rem  without opening napari.
rem
rem  How to use (any of these):
rem    - Drag a data folder (or several) onto this file.
rem    - Drag a .txt file listing folders onto this file. Separate
rem      folders with commas and/or new lines.
rem    - Double-click this file and paste a folder or .txt path.
rem
rem  For each folder: the brightest channel becomes the reference,
rem  Mutual Information finds the shifts on the automatic ROI, and
rem  corrected .lux.h5 files are written to a new folder next to the
rem  source, named  <folder>_MMDDYY_HHMM_shifted
rem
rem  A raw experiment folder (one containing raw\stack_... folders) is
rem  handled differently: the centre tile is registered and
rem  landmarks.lmvx.json is written into the experiment folder for the
rem  Luxendo Image Processor. No data is rewritten.
rem  (If SHIFTS is set below, registration is skipped and those same
rem  shifts are applied to every fused folder instead; raw experiment
rem  folders are skipped.)
rem ================================================================

rem ================================================================
rem  USER SETTINGS - the only lines you should need to edit
rem ================================================================

rem  Name of the conda environment shifter is installed in
rem  (or the full path to it, e.g. D:\envs\shifter).
set "ENV_NAME=shifter"

rem  Folder where Anaconda / Miniconda / Miniforge is installed, e.g.
rem      C:\Users\yourname\anaconda3
rem      C:\ProgramData\anaconda3
rem  Leave empty to auto-detect (checks PATH, then common locations).
rem  To find it: open Anaconda Prompt and run   where conda
set "CONDA_ROOT="

rem  Registration search range in voxels. XY_RANGE=0 means no XY search
rem  (only the Z shift is registered).
set "XY_RANGE=0"
set "Z_RANGE=90"

rem  Height of the automatic registration ROI in Y voxels.
set "ROI_Y=2"

rem  Percent of system RAM the export may use.
set "RAM_PERCENT=90"

rem  Write low-resolution pyramid layers: yes or no.
set "PYRAMIDS=yes"

rem  What to do with each folder:
rem    auto  = raw experiment folders -> landmarks, others -> shifted data
rem    raw   = always write landmarks (folders must be raw experiments)
rem    fused = always register and write shifted data
set "MODE=auto"

rem  Raw experiments: reference timepoint (e.g. 0). Leave empty to use
rem  the first timepoint.
set "REF_TIMEPOINT="

rem  Fixed shifts. Leave empty to find the shifts by registration.
rem  If set, registration is skipped and the SAME shifts are applied to
rem  every folder. Format: CHANNEL:X,Y,Z in voxels, several separated
rem  by ";". Channels are numbered from 0 in filename order; channels
rem  not listed are not shifted. XY_RANGE, Z_RANGE and ROI_Y are then
rem  ignored. Example: shift channel 1 by -12 in Z, channel 2 by +5 in Z:
rem      set "SHIFTS=1:0,0,-12; 2:0,0,5"
set "SHIFTS="

rem ================================================================
rem  Nothing below here should need changing
rem ================================================================

set "OPTS=--xy-range %XY_RANGE% --z-range %Z_RANGE% --roi-y %ROI_Y% --ram %RAM_PERCENT%"
if /i "%PYRAMIDS%"=="no" set "OPTS=%OPTS% --no-pyramids"
set "OPTS=%OPTS% --mode %MODE%"
if defined REF_TIMEPOINT set "OPTS=%OPTS% --ref-timepoint %REF_TIMEPOINT%"
if defined SHIFTS set "OPTS=%OPTS% --shift "%SHIFTS%""

if defined CONDA_ROOT goto :check_root

rem --- 1. conda already on PATH? ---
for /f "delims=" %%F in ('where conda 2^>nul') do (
    if not defined CONDA_ROOT call :root_from_exe "%%F"
)
if defined CONDA_ROOT goto :check_root

rem --- 2. common install locations ---
for %%D in (
    "C:\Luxendo\tracking\Python\Anaconda38wind"
    "%USERPROFILE%\anaconda3"
    "%USERPROFILE%\miniconda3"
    "%USERPROFILE%\miniforge3"
    "%LOCALAPPDATA%\anaconda3"
    "%LOCALAPPDATA%\miniconda3"
    "C:\ProgramData\anaconda3"
    "C:\ProgramData\miniconda3"
    "C:\ProgramData\miniforge3"
) do (
    if not defined CONDA_ROOT if exist "%%~D\Scripts\activate.bat" set "CONDA_ROOT=%%~D"
)
if defined CONDA_ROOT goto :check_root

echo ERROR: Could not find an Anaconda / Miniconda installation.
echo Open this file in Notepad and set CONDA_ROOT at the top.
goto :fail

:check_root
if exist "%CONDA_ROOT%\Scripts\activate.bat" goto :activate
echo ERROR: No conda installation found at:
echo     %CONDA_ROOT%
echo Check the CONDA_ROOT setting at the top of this file.
goto :fail

:activate
echo Using conda at: %CONDA_ROOT%
echo Activating environment: %ENV_NAME%
call "%CONDA_ROOT%\Scripts\activate.bat" "%ENV_NAME%"
if errorlevel 1 goto :bad_env

python -c "import shifter.headless" >nul 2>&1
if errorlevel 1 goto :no_shifter

if not "%~1"=="" goto :run_args

echo.
echo Drag a data folder or a .txt list of folders into this window,
echo or paste the path, then press Enter.
set "INPUT="
set /p "INPUT=Path: "
if not defined INPUT goto :fail
set "INPUT=%INPUT:"=%"
echo.
python -m shifter.headless "%INPUT%" %OPTS%
goto :done

:run_args
echo.
python -m shifter.headless %* %OPTS%

:done
if errorlevel 1 goto :fail
echo.
echo All done.
pause
exit /b 0

:bad_env
echo ERROR: Could not activate the conda environment "%ENV_NAME%".
echo Check the ENV_NAME setting at the top of this file.
echo To list your environments: open Anaconda Prompt and run   conda env list
goto :fail

:no_shifter
echo ERROR: shifter (with headless mode) is not installed in the environment "%ENV_NAME%".
echo See the Installation section of README.md.
goto :fail

:fail
echo.
pause
exit /b 1

rem ----------------------------------------------------------------
rem  Given the path to conda.exe / conda.bat, find the install root
rem  (the folder containing Scripts\activate.bat). conda lives in
rem  <root>\condabin, <root>\Scripts or <root>\Library\bin.
rem ----------------------------------------------------------------
:root_from_exe
set "_dir=%~dp1"
for %%P in ("%_dir%..") do set "_root=%%~fP"
if exist "%_root%\Scripts\activate.bat" (set "CONDA_ROOT=%_root%" & goto :eof)
for %%P in ("%_dir%..\..") do set "_root=%%~fP"
if exist "%_root%\Scripts\activate.bat" set "CONDA_ROOT=%_root%"
goto :eof
