@echo off
REM One-click launcher for the live webcam demo (double-click this file).
REM A camera window opens; make a thumbs-up to trigger. Press 'q' to quit.
cd /d "%~dp0"
"venv\Scripts\python.exe" demo_webcam.py %*
echo.
echo ================================================================
echo  Demo kapandi. Hata varsa yukarida gorunur. Kapatmak icin bir tusa bas.
echo ================================================================
pause >nul
