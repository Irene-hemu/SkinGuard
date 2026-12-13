@echo off
setlocal
cd /d "%~dp0"
if not defined SKINGUARD_PYTHON (
  if exist ".venv\Scripts\python.exe" (
    set "SKINGUARD_PYTHON=.venv\Scripts\python.exe"
  ) else if exist "E:\anaconda\envs\medsam2\python.exe" (
    set "SKINGUARD_PYTHON=E:\anaconda\envs\medsam2\python.exe"
  ) else (
    set "SKINGUARD_PYTHON=python"
  )
)
set "PYTHONPATH=%CD%\src"
"%SKINGUARD_PYTHON%" -c "import fastapi, uvicorn, PIL"
if errorlevel 1 (
  echo Python %SKINGUARD_PYTHON% cannot import fastapi, uvicorn, PIL.
  echo Set SKINGUARD_PYTHON to a project Python environment and retry.
  pause
  exit /b 1
)
start "SkinGuard worker" "%SKINGUARD_PYTHON%" -m skinguard.worker
start "" "http://127.0.0.1:8765"
"%SKINGUARD_PYTHON%" -m uvicorn skinguard.api:factory --factory --host 127.0.0.1 --port 8765
