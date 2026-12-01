@echo off
setlocal
set "pluto_env=%USERPROFILE%\anaconda3\envs\pluto"
set "PATH=%pluto_env%;%pluto_env%\Library\bin;%pluto_env%\Scripts;%PATH%"
set "PYTHONUTF8=1"
"%pluto_env%\python.exe" -B "%~dp0distance_model.py" live
if errorlevel 1 pause
