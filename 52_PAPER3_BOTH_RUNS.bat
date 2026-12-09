@echo off
rem Step 52: Paper 3 analyses on both five-fold runs (CPU only, no training, about 10-20 minutes).
rem Put this file and paper3_uncertainty.py in the project folder (the one with config.py).
cd /d "%~dp0"
if not exist config.py (
  echo This file must be in the project folder, next to config.py.
  pause
  exit /b 1
)
echo === early-stopping five-fold run
set P3_CV_RUN=cv5_msgf
lungenv\Scripts\python.exe paper3_uncertainty.py
echo === fixed-30-epoch five-fold run
set P3_CV_RUN=cv5_msgf_last
lungenv\Scripts\python.exe paper3_uncertainty.py
echo.
echo SEND the folders  work\paper3  and  work\paper3_cv5_msgf_last  (both small).
pause
