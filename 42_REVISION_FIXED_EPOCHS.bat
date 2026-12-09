@echo off
rem Step 42: re-run the revision analyses on the fixed-30-epoch five-fold model (CPU, a few minutes).
rem Put this file and revision_analyses.py in the project folder (the one with config.py).
cd /d "%~dp0"
if not exist config.py (
  echo This file must be in the project folder, next to config.py.
  pause
  exit /b 1
)
set REV_CV_RUN=cv5_msgf_last
lungenv\Scripts\python.exe revision_analyses.py
echo.
echo SEND the folder  work\revision_cv5_msgf_last  (it is small).
pause
