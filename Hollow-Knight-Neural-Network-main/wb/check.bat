@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] venv not found. Run setup_env.bat first.
    exit /b 1
)
"%~dp0venv\Scripts\python.exe" "%~dp0runtime\check.py" %*
exit /b %ERRORLEVEL%
