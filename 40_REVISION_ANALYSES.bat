@echo off
title STEP 40 - Paper 1 revision: extra analyses (CPU only, about 10-20 min)
cd /d "%~dp0"
echo ============================================================
echo  STEP 40: calibration, triage baselines, size per nodule, gate,
echo  LUNA25 subgroups, seeds and Holm p-values for the sponsor review.
echo  Needs NO GPU. Uses the saved predictions.csv files only.
echo  On this PC it analyses the development fold (subset 9).
echo ============================================================
rem LUNA16 lives two folders up on this PC (E:\FYP\LUNA16): only the CSVs and subset 9 are needed
if exist "E:\FYP\LUNA16\annotations.csv" (
  set "LUNA16_ROOT=E:\FYP\LUNA16"
  set "ANNOTATIONS_CSV=E:\FYP\LUNA16\annotations.csv"
  set "CANDIDATES_CSV=E:\FYP\LUNA16\candidates_V2.csv"
)
if exist "E:\FYP\LUNA16\evaluationScript\annotations\annotations_excluded.csv" set "EXCLUDED_CSV=E:\FYP\LUNA16\evaluationScript\annotations\annotations_excluded.csv"
set PY=lungenv\Scripts\python.exe run_logged.py 40_revision_analyses
%PY% revision_analyses.py
echo.
echo SEND  the folder  work\revision  and  logs\40_revision_analyses.txt
pause
