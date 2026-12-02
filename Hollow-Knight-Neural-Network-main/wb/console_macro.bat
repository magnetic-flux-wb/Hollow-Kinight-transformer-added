@echo off
setlocal
cd /d "%~dp0"
title Hollow Knight PPO - Web Console (macro)
mode con cols=110 lines=35 >nul 2>&1

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] venv not found. Run setup_env.bat first.
    if not "%HKWB_NO_PAUSE%"=="1" pause >nul
    exit /b 1
)

echo.
echo  ==============================================================
echo    Hollow Knight PPO - Web Console  [macro action space]
echo    config: config.macro.toml
echo    Training does NOT start until you confirm in the web page.
echo  ==============================================================
echo.

"%~dp0venv\Scripts\python.exe" "%~dp0runtime\web_console.py" --config "%~dp0config.macro.toml" %*
set "CODE=%ERRORLEVEL%"

echo.
echo [INFO] console exit code: %CODE%
if not "%HKWB_NO_PAUSE%"=="1" (
    echo Press any key to close this window...
    pause >nul
)
exit /b %CODE%
