@echo off
title STEP 40 - Paper 1 revision: extra analyses (CPU only, about 10-20 min)
cd /d "%~dp0"
echo ============================================================
echo  STEP 40: calibration, triage baselines, size per nodule, gate,
echo  LUNA25 subgroups, seeds and Holm p-values for the sponsor review.
echo  Needs NO GPU. Uses the saved predictions.csv files only.
echo  Run it on the PC that has  work\runs\cv5_msgf_f1 ... f5
echo  (the five-fold runs). It also works without them (then only
echo  the development fold is analysed).
echo ============================================================
set PY=lungenv\Scripts\python.exe run_logged.py 40_revision_analyses
%PY% revision_analyses.py
echo.
echo SEND  the folder  work\revision  and  logs\40_revision_analyses.txt
pause
