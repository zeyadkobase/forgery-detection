@echo off
cd /d "%~dp0"
if exist fusion.keras (
  if not exist .fusion\Scripts\python.exe (
    echo See README.md for the one-time TensorFlow setup.
    pause
    exit /b 1
  )
  .fusion\Scripts\python.exe server.py --open
) else (
  python server.py --open
)
if errorlevel 1 pause
