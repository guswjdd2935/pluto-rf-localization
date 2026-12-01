@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "rf_env=%USERPROFILE%\anaconda3\envs\khj"
if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\pythonw.exe" set "rf_env=%CONDA_PREFIX%"
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\pythonw.exe" (
    start "" "%VIRTUAL_ENV%\Scripts\pythonw.exe" -B "%~dp0run_demo.py"
    exit /b
)
if exist "%~dp0..\.venv\Scripts\pythonw.exe" (
    start "" "%~dp0..\.venv\Scripts\pythonw.exe" -B "%~dp0run_demo.py"
    exit /b
)
if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" -B "%~dp0run_demo.py"
    exit /b
)
if not exist "%rf_env%\pythonw.exe" goto fallback
set "PATH=%rf_env%;%rf_env%\Library\bin;%rf_env%\Scripts;%PATH%"
start "" "%rf_env%\pythonw.exe" -B "%~dp0run_demo.py"
exit /b %errorlevel%
:fallback
where pythonw.exe >nul 2>nul
if errorlevel 1 goto missing
start "" pythonw.exe -B "%~dp0run_demo.py"
exit /b %errorlevel%
:missing
echo Python for Windows was not found. See README.md for setup.
pause
exit /b 1
