@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"
set "rf_env=%USERPROFILE%\anaconda3\envs\khj"
if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "rf_env=%CONDA_PREFIX%"
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" (
    set "rf_python=%VIRTUAL_ENV%\Scripts\python.exe"
    goto ready
)
if exist "%~dp0..\..\.venv\Scripts\python.exe" (
    set "rf_python=%~dp0..\..\.venv\Scripts\python.exe"
    goto ready
)
if exist "%rf_env%\python.exe" goto khj
where python >nul 2>nul
if errorlevel 1 goto no_python
set "rf_python=python"
goto ready

:khj
set "rf_python=%rf_env%\python.exe"
set "PATH=%rf_env%;%rf_env%\Library\bin;%rf_env%\Scripts;%PATH%"

:ready
if not "%~1"=="" goto arguments

:menu
echo.
echo RF 3x3 Collector
echo Python: "%rf_python%"
echo   1. Collect with Pluto
echo   2. Simulate without hardware
echo   3. Validate normal and blind scenarios
echo   4. View saved CSI
echo   5. Pluto demo collection: DEMO_1-5, DEMO_6 entry, DEMO_7 exit
echo   0. Exit
choice /c 123450 /n /m "Select [1/2/3/4/5/0]: "
if errorlevel 6 goto done
if errorlevel 5 goto demo
if errorlevel 4 goto viewer
if errorlevel 3 goto validate
if errorlevel 2 goto simulate
if errorlevel 1 goto collect
goto done

:collect
"%rf_python%" -B "%~dp0run_collection.py"
goto result

:demo
"%rf_python%" -B "%~dp0run_collection.py" --demo-route
goto result

:simulate
"%rf_python%" -B "%~dp0run_collection.py" --simulate
goto result

:validate
"%rf_python%" -B "%~dp0run_collection.py" --validate
if errorlevel 1 goto result
"%rf_python%" -B "%~dp0run_collection.py" --blind-route --validate
goto result

:viewer
"%rf_python%" -B "%~dp0run_collection.py" --view-csi
goto result

:result
if errorlevel 1 echo Execution failed. See the error above.
pause
goto menu

:arguments
"%rf_python%" -B "%~dp0run_collection.py" %*
exit /b %errorlevel%

:no_python
echo Python was not found. Activate the existing khj environment and run this file again.
pause
exit /b 1

:done
exit /b 0
