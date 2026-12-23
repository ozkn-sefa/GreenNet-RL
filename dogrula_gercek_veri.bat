@echo off
cd /d "%~dp0"
echo ============================================================
echo   GreenNet-RL Final - Gercek Veri (Alibaba PAI 2020) Testi
echo ============================================================

if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" scripts\verify_real_trace_final.py
    goto :end
)
if exist "..\venv\Scripts\python.exe" (
    "..\venv\Scripts\python.exe" scripts\verify_real_trace_final.py
    goto :end
)
if exist "..\GreenNet-RL-Final1\venv\Scripts\python.exe" (
    "..\GreenNet-RL-Final1\venv\Scripts\python.exe" scripts\verify_real_trace_final.py
    goto :end
)
where python >nul 2>nul
if %errorlevel%==0 (
    python scripts\verify_real_trace_final.py
    goto :end
)
where py >nul 2>nul
if %errorlevel%==0 (
    py scripts\verify_real_trace_final.py
    goto :end
)

echo [HATA] Python bulunamadi. Kurulum:
echo   python -m venv venv
echo   venv\Scripts\pip install -r requirements.txt

:end
pause
