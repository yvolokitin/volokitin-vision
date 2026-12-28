@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
if not "%~2"=="" goto usage
if not defined LOCALAPPDATA exit /b 2
set "LAB=%LOCALAPPDATA%\VV-PTL-lab"
set "WEIGHTS=%LAB%\field-0.4.0.pt"
set "PY=%CD%\.venv\Scripts\python.exe"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
if /I "%~1"=="setup" goto setup
if /I "%~1"=="start" goto start
if /I "%~1"=="resume" goto start
if "%~1"=="stop" goto inspect
if "%~1"=="status" goto inspect
:usage
echo PTL.cmd setup    Install in .venv, verify weights, run one CPU smoke test
echo PTL.cmd start    Compare whole and tiled views until stopped
echo PTL.cmd status   Read progress in a second window
echo PTL.cmd stop     Stop after the current comparison
echo PTL.cmd resume   Continue an interrupted continuous run only
echo See docs\ptl-windows.md for photos, reports and sign-in recovery
if /I "%~1"=="help" exit /b 0
exit /b 2

:setup
if exist "%PY%" goto install
py -3.12 -m venv .venv
if errorlevel 1 exit /b 1
:install
"%PY%" -m pip install -e ".[field]"
if errorlevel 1 exit /b 1
"%PY%" -m tools.research check
if errorlevel 1 exit /b 1
"%PY%" -m unittest discover -s tests -p "test_ptl*.py"
if errorlevel 1 exit /b 1
if not exist "%LAB%\" mkdir "%LAB%"
if not exist "%LAB%\" exit /b 1
if exist "%WEIGHTS%" goto smoke
"%PY%" -m tools.fetch_field --output "%WEIGHTS%"
if errorlevel 1 exit /b 1
:smoke
"%PY%" -m tools.ptl run --mode compare --checkpoint "%WEIGHTS%" --output "%LAB%\smoke"
if errorlevel 1 exit /b 1
echo PTL ready. Optional photos go in "%LAB%\photos" before start.
exit /b 0

:inspect
if not exist "%PY%" goto missing
"%PY%" -m tools.ptl %1 --output "%LAB%\pairs"
exit /b %errorlevel%

:start
if not exist "%PY%" goto missing
if not exist "%WEIGHTS%" goto missing
set "RECOVER="
if /I "%~1"=="resume" set "RECOVER=--resume-only"
set "INPUT=%CD%\assets\volokitin-vision-1280x640.jpg"
if exist "%LAB%\photos\" set "INPUT=%LAB%\photos"
"%PY%" -m tools.ptl run --mode compare --checkpoint "%WEIGHTS%" --image "%INPUT%" --output "%LAB%\pairs" --forever --interval 5 %RECOVER%
exit /b %errorlevel%

:missing
echo Run PTL.cmd setup first.
exit /b 1

