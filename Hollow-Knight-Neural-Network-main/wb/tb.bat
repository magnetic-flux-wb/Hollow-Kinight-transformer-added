@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] venv not found. Run setup_env.bat first.
    exit /b 1
)
echo TensorBoard: http://127.0.0.1:6006
echo logdir     : %~dp0runs\tb
echo Press Ctrl+C to stop.
echo.
"%~dp0venv\Scripts\python.exe" -m tensorboard.main --logdir "%~dp0runs\tb" --port 6006 --reload_interval 5 --samples_per_plugin scalars=20000
exit /b %ERRORLEVEL%
