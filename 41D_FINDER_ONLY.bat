@echo off
setlocal EnableExtensions
set "SRC=%~dp0"
set "SEARCH=D:\Studentss"
echo Looking for the LungScan project inside %SEARCH% ...
set "PROJ="
rem 1) the folder that has the five-fold runs (work\runs\cv5_msgf_f1)
for /f "delims=" %%F in ('dir /s /b /ad "%SEARCH%\cv5_msgf_f1" 2^>nul') do (
  if not defined PROJ for %%A in ("%%F\..\..\..") do if exist "%%~fA\train.py" set "PROJ=%%~fA"
)
rem 2) otherwise any folder with train.py + model.py + work\runs
if not defined PROJ for /f "delims=" %%F in ('dir /s /b "%SEARCH%\model.py" 2^>nul') do (
  if not defined PROJ if exist "%%~dpFtrain.py" if exist "%%~dpFwork\runs" set "PROJ=%%~dpF"
)
if not defined PROJ (
  echo.
  echo !!! Could not find the project in %SEARCH%.
  echo     It must contain train.py, model.py and work\runs . Send me a screenshot of %SEARCH% .
  pause & exit /b 1
)
if "%PROJ:~-1%"=="\" set "PROJ=%PROJ:~0,-1%"
echo Project folder: %PROJ%
if exist "%PROJ%\work\runs\cv5_msgf_f1" (echo Five-fold runs: found) else (echo Five-fold runs: NOT found - only the development fold will be analysed)

rem copy the new/updated code next to the project (old runs and results are not touched)
for %%f in (revision_analyses.py train.py baselines.py cv5.py eval_end_to_end.py) do (
  if exist "%SRC%%%f" if /i not "%SRC%"=="%PROJ%\" copy /y "%SRC%%%f" "%PROJ%\%%f" >nul
)

rem python: the project's lungenv, otherwise any lungenv / venv under the search folder, otherwise python on PATH
set "PYEXE="
if exist "%PROJ%\lungenv\Scripts\python.exe" set "PYEXE=%PROJ%\lungenv\Scripts\python.exe"
if not defined PYEXE for /f "delims=" %%P in ('dir /s /b "%SEARCH%\python.exe" 2^>nul ^| findstr /i "\\Scripts\\python.exe"') do if not defined PYEXE set "PYEXE=%%P"
if not defined PYEXE set "PYEXE=python"
echo Python: %PYEXE%
cd /d "%PROJ%"
if not exist logs mkdir logs


echo ============================================================
echo  PART D ONLY: candidate finder + model on subsets 0-8
echo  (each subset scored by the five-fold model that never saw it).
echo  No training. About 2 h per subset at normal speed, 9 subsets.
echo  If it stops, double-click again: finished subsets are skipped.
echo  Do NOT run the doctor app at the same time.
echo ============================================================
rem make sure the project has the UPDATED code (it must know the option --run); if not, look for it anywhere in D:\Studentss
for %%f in (eval_end_to_end.py revision_analyses.py) do call :ensure %%f
findstr /c:"model_run" "%PROJ%\eval_end_to_end.py" >nul 2>&1 || (
  echo.
  echo !!! Could not find the updated eval_end_to_end.py anywhere in %SEARCH%.
  echo     Unzip Revision_files_for_uni_PC.zip somewhere in %SEARCH% and run this again.
  pause & exit /b 1
)
set PY="%PYEXE%" run_logged.py 41D_finder_subsets
call :sub 8 msgf_f9
call :sub 0 cv5_msgf_f1
call :sub 1 cv5_msgf_f1
call :sub 2 cv5_msgf_f2
call :sub 3 cv5_msgf_f2
call :sub 4 cv5_msgf_f3
call :sub 5 cv5_msgf_f3
call :sub 6 cv5_msgf_f4
call :sub 7 cv5_msgf_f4

echo === analyses (adds the pooled finder result)
%PY% revision_analyses.py
echo.
echo DONE. SEND  %PROJ%\work\revision  (whole folder)  and  %PROJ%\logs\41D_finder_subsets.txt
pause
exit /b

:ensure
rem %1 = file name. Keep the project's copy if it is already the revision version (contains "model_run" / "finder_other_subsets").
set "KEY=model_run"
if /i "%1"=="revision_analyses.py" set "KEY=finder_other_subsets"
findstr /c:"%KEY%" "%PROJ%\%1" >nul 2>&1 && exit /b 0
for /f "delims=" %%G in ('dir /s /b "%SEARCH%\%1" 2^>nul') do (
  findstr /c:"%KEY%" "%%G" >nul 2>&1 && (
    echo Using updated %1 from %%~dpG
    copy /y "%%G" "%PROJ%\%1" >nul
    exit /b 0
  )
)
exit /b 0

:sub
if exist "work\end_to_end\v5_subset%1_fast\metrics.json" (
  echo subset %1 already done - skipped
  exit /b 0
)
echo === subset %1  (model %2)
set N=0
:again
%PY% eval_end_to_end.py --subset %1 --fast --run %2
if not errorlevel 1 exit /b 0
set /a N+=1
if %N% GEQ 3 exit /b 1
echo Stopped - trying again (%N% of 2) ...
timeout /t 20 >nul
goto again
