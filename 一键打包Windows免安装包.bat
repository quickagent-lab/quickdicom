@echo off
chcp 65001 >nul
echo ========================================================
echo   QuickDICOM Windows x64 免安装绿色版 一键打包工具
echo ========================================================
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build-win-portable.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [失败] 打包过程出错，请查看上方报错信息。
    pause
    exit /b %ERRORLEVEL%
)
echo.
echo [成功] 免安装包已生成在 dist 目录中！
pause
