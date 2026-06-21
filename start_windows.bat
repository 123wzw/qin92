@echo off
chcp 65001 >nul
echo ========================================================
echo   NeRStudio - 3D Scene Reconstruction & Editing System
echo ========================================================
echo.
echo [1/3] Starting Python Backend Server (port 8765)...
start "NeRStudio Backend" cmd /k "cd /d %~dp0 && python main.py --host 0.0.0.0 --port 8765"
echo.
timeout /t 3 /nobreak >nul
echo.
echo [2/3] Installing Frontend Dependencies (if needed)...
cd /d %~dp0frontend
if not exist "node_modules" (
    call npm install
)
echo.
echo [3/3] Starting Frontend Dev Server (port 5173)...
start "NeRStudio Frontend" cmd /k "cd /d %~dp0frontend && npm run dev"
echo.
echo ========================================================
echo   Services started:
echo   Backend API:  http://127.0.0.1:8765
echo   Frontend UI:  http://127.0.0.1:5173
echo ========================================================
echo.
pause
