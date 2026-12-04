@echo off
setlocal EnableExtensions
set "SRC=%~dp0"
set "PROJ="
rem find the LungScan project: first a folder with the five-fold runs, then any folder with train.py + work\runs
for %%R in ("D:\Studentss" "E:\FYP" "%~dp0..") do if not defined PROJ (
  if exist "%%~R" for /f "delims=" %%F in ('dir /s /b /ad "%%~R\cv5_msgf_f1" 2^>nul') do (
    if not defined PROJ for %%A in ("%%F\..\..\..") do if exist "%%~fA\train.py" set "PROJ=%%~fA"
  )
)
for %%R in ("D:\Studentss" "E:\FYP" "%~dp0..") do if not defined PROJ (
  if exist "%%~R" for /f "delims=" %%F in ('dir /s /b "%%~R\model.py" 2^>nul') do (
    if not defined PROJ if exist "%%~dpFtrain.py" if exist "%%~dpFwork\runs" if exist "%%~dpFlungenv" set "PROJ=%%~dpF"
  )
)
if not defined PROJ (
  echo !!! Could not find the LungScan project in D:\Studentss or E:\FYP. Send me a screenshot.
  pause & exit /b 1
)
if "%PROJ:~-1%"=="\" set "PROJ=%PROJ:~0,-1%"
echo Project folder: %PROJ%
for %%f in (paper3_uncertainty.py paper4_benchmark.py revision_analyses.py eval_end_to_end.py) do (
  if exist "%SRC%%%f" if /i not "%SRC%"=="%PROJ%\" copy /y "%SRC%%%f" "%PROJ%\%%f" >nul
)
set "PYEXE=%PROJ%\lungenv\Scripts\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"
echo Python: %PYEXE%
cd /d "%PROJ%"
if not exist logs mkdir logs
rem LUNA16 on the laptop lives in E:\FYP\LUNA16
if not exist "%PROJ%\LUNA16\annotations.csv" if exist "E:\FYP\LUNA16\annotations.csv" (
  set "LUNA16_ROOT=E:\FYP\LUNA16"
  set "ANNOTATIONS_CSV=E:\FYP\LUNA16\annotations.csv"
  set "CANDIDATES_CSV=E:\FYP\LUNA16\candidates_V2.csv"
  if exist "E:\FYP\LUNA16\evaluationScript\annotations\annotations_excluded.csv" set "EXCLUDED_CSV=E:\FYP\LUNA16\evaluationScript\annotations\annotations_excluded.csv"
)

echo ============================================================
echo  PAPER 3: uncertainty study (CPU only, about 15-30 min)
echo  Run on the UNI PC (it has the five-fold predictions).
echo  Before running: copy the folder  work\robustness  from the laptop
echo  (E:\FYP\lungscan_backup\lungscan_backup\lungscan\work\robustness)
echo  into  %PROJ%\work\robustness  if it is not there yet.
echo ============================================================
if exist "%PROJ%\work\robustness\pred_clean.csv" (echo Robustness predictions: found) else (echo Robustness predictions: NOT found - the corrupted-scan part will be skipped)
"%PYEXE%" run_logged.py 50_paper3 paper3_uncertainty.py
echo.
echo SEND  %PROJ%\work\paper3  (whole folder)  and  %PROJ%\logs\50_paper3.txt
pause
