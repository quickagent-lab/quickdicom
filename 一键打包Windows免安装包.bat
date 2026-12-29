@echo off
setlocal
echo ========================================================
echo   QuickDICOM Windows x64 Portable Packager
echo ========================================================
echo.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build-win-portable.ps1"
if errorlevel 1 (
    echo.
    echo [FAILED] Build exited with error %ERRORLEVEL%.
    pause
    exit /b %ERRORLEVEL%
)
echo.
echo [OK] Portable ZIP generated in dist folder.
pause
