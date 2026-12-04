@echo off
setlocal
set "PYTHONUTF8=1"
set "FRANKA_EXPERIMENT_MODE=single_elbow"
set "REFERENCE_MODE=camera"
if not exist "%~dp0..\NNtrain\.venv\Scripts\pythonw.exe" (
  echo Missing existing NNtrain Python environment.
  pause
  exit /b 1
)
start "" "%~dp0..\NNtrain\.venv\Scripts\pythonw.exe" "%~dp0windows_viewer.py"
