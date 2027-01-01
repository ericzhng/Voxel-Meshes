@echo off
rem Start the Voxel Meshes web UI and open it in the default browser.
rem
rem Usage: run_app.bat [trame options]     e.g.  run_app.bat --port 8090
rem The app restarts by itself when a .py file under src changes; reload the browser tab then.
rem Set VOXELMESH_NOWATCH=1 to run once without the watcher.
rem Set VOXELMESH_PYTHON to override the python found on PATH.
rem
rem Author: Hui Zhang <buaa.zhanghui@gmail.com>
rem Date: 2026-12-20
rem Copyright: (c) 2026 Hui Zhang. All rights reserved.
setlocal

if not defined VOXELMESH_PYTHON (
    for /f "delims=" %%I in ('where python 2^>nul') do if not defined VOXELMESH_PYTHON set "VOXELMESH_PYTHON=%%I"
)
if not defined VOXELMESH_PYTHON (
    echo Python not found on PATH.
    echo Activate an environment or set VOXELMESH_PYTHON to python.exe.
    pause
    exit /b 1
)
if not exist "%VOXELMESH_PYTHON%" (
    echo Python not found: "%VOXELMESH_PYTHON%"
    echo Set VOXELMESH_PYTHON to the python.exe of an environment with the app's dependencies.
    pause
    exit /b 1
)

rem The package need not be installed: import it from src next to this file.
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"

echo Starting Voxel Meshes. Close this window or press Ctrl+C to stop.
if defined VOXELMESH_NOWATCH (
    "%VOXELMESH_PYTHON%" -m voxelmesh_web %*
) else (
    "%VOXELMESH_PYTHON%" "%~dp0scripts\watch_run.py" %*
)
if errorlevel 1 (
    echo.
    echo The app stopped with an error. See the messages above.
    pause
    exit /b 1
)
