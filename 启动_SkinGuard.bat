@echo off
setlocal
cd /d "%~dp0"
if not defined SKINGUARD_PYTHON set "SKINGUARD_PYTHON=.venv\Scripts\python.exe"
set "PYTHONPATH=%CD%\src"
"%SKINGUARD_PYTHON%" -c "import fastapi, uvicorn, PIL"
if errorlevel 1 (
  echo Set SKINGUARD_PYTHON to the project Python environment.
  pause
  exit /b 1
)
start "SkinGuard worker" "%SKINGUARD_PYTHON%" -m skinguard.worker
start "" "http://127.0.0.1:8765"
"%SKINGUARD_PYTHON%" -m uvicorn skinguard.api:factory --factory --host 127.0.0.1 --port 8765
