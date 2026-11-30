@echo off
title STEP 41 - Paper 1 revision: new GPU experiments (resumable, about 2-3 days in total)
cd /d "%~dp0"
echo ============================================================
echo  STEP 41: new experiments asked for by the sponsor review.
echo  Run on the GPU PC. If it stops, double-click again: finished
echo  parts are skipped. The parts run in order of importance, so you
echo  can stop after any part and send what is done.
echo   A  TTA-only and MC-only scoring of the paper model   (~2 h)
echo   B  key ablations with 2 more seeds (10 epochs each)   (~14 h)
echo   C  3D ResNet-18 with a small-input stem               (~15-20 h)
echo   D  candidate finder on subsets 0-8 (fold models)      (~16 h)
echo   E  five-fold CV again with a fixed 30 epochs          (~35-40 h)
echo  Do NOT run the doctor app at the same time.
echo ============================================================
set PY=lungenv\Scripts\python.exe run_logged.py 41_revision_gpu

echo === A: TTA only / MC dropout only (development fold, test subset 9)
if not exist work\runs\msgf_f9\eval_subset9_ttaonly\metrics.json call :run evaluate.py --run msgf_f9 --mc 1 --tag _ttaonly
if not exist work\runs\msgf_f9\eval_subset9_mconly\metrics.json call :run evaluate.py --run msgf_f9 --no-tta --tag _mconly

echo === B: seeds 1 and 2 for the full model and the three key ablations
for %%S in (1 2) do (
  call :run train.py --name abl_full_s%%S      --epochs 10 --workers 8 --resume --seed %%S
  call :run train.py --name abl_nocontext_s%%S --epochs 10 --workers 8 --resume --seed %%S --no-context
  call :run train.py --name abl_concat_s%%S    --epochs 10 --workers 8 --resume --seed %%S --fusion concat
  call :run train.py --name abl_bce_s%%S       --epochs 10 --workers 8 --resume --seed %%S --loss bce
)
for %%R in (abl_full_s1 abl_nocontext_s1 abl_concat_s1 abl_bce_s1 abl_full_s2 abl_nocontext_s2 abl_concat_s2 abl_bce_s2) do (
  if not exist work\runs\%%R\eval_subset9_plain\metrics.json call :run evaluate.py --run %%R --no-tta --mc 1 --tag _plain --n-boot 200 --workers 8
)

echo === C: 3D ResNet-18 with the small-input stem (same protocol as the paper)
call :run train.py --name base_r3d18s --arch resnet3d18s --resume
if not exist work\runs\base_r3d18s\eval_subset9\metrics.json call :run evaluate.py --run base_r3d18s

echo === D: candidate finder + model on subsets the finder was not tuned on
call :run eval_end_to_end.py --subset 8 --fast --run msgf_f9
call :run eval_end_to_end.py --subset 0 --fast --run cv5_msgf_f1
call :run eval_end_to_end.py --subset 1 --fast --run cv5_msgf_f1
call :run eval_end_to_end.py --subset 2 --fast --run cv5_msgf_f2
call :run eval_end_to_end.py --subset 3 --fast --run cv5_msgf_f2
call :run eval_end_to_end.py --subset 4 --fast --run cv5_msgf_f3
call :run eval_end_to_end.py --subset 5 --fast --run cv5_msgf_f3
call :run eval_end_to_end.py --subset 6 --fast --run cv5_msgf_f4
call :run eval_end_to_end.py --subset 7 --fast --run cv5_msgf_f4

echo === E: five-fold CV with a fixed training length (final epoch kept, no early stopping)
call :run cv5.py run --arch msgf_last
%PY% cv5.py triage

echo === analyses
%PY% revision_analyses.py
echo.
echo SEND  the folder  work\revision,  work\cv5\cv5_summary.csv,  work\cv5\cv5_triage.csv
echo       and  logs\41_revision_gpu.txt
pause
exit /b

:run
set N=0
:again
%PY% %*
if not errorlevel 1 exit /b 0
set /a N+=1
if %N% GEQ 6 exit /b 1
echo Stopped - continuing (try %N% of 5) ...
timeout /t 20 >nul
goto again
