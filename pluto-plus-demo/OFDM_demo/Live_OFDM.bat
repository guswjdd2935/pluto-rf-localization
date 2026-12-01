@echo off
setlocal
set "pluto_env=%USERPROFILE%\anaconda3\envs\pluto"
set "PATH=%pluto_env%;%pluto_env%\Library\bin;%pluto_env%\Scripts;%PATH%"
set "PYTHONUTF8=1"
if not exist "%pluto_env%\python.exe" (
    echo Python was not found in the Anaconda pluto environment.
    pause
    exit /b 1
)
"%pluto_env%\python.exe" -B "%~dp0..\..\PLUTO_RF_SENSING\experiment\collection\run_collection.py" --live-ofdm
if errorlevel 1 pause
