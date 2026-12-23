@echo off
cd /d "%~dp0"
echo ============================================================
echo   GreenNet-RL Final - Fat-Tree k=6 (1 Gbps Full-Duplex)
echo   Varsayilan Model: PPO Cont-27G-LowLat (Tablosuz/Kalkansiz)
echo ============================================================

if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" run.py --host 127.0.0.1 --port 8000
    goto :end
)
if exist "..\venv\Scripts\python.exe" (
    "..\venv\Scripts\python.exe" run.py --host 127.0.0.1 --port 8000
    goto :end
)
if exist "..\GreenNet-RL-Final1\venv\Scripts\python.exe" (
    "..\GreenNet-RL-Final1\venv\Scripts\python.exe" run.py --host 127.0.0.1 --port 8000
    goto :end
)
where python >nul 2>nul
if %errorlevel%==0 (
    python run.py --host 127.0.0.1 --port 8000
    goto :end
)
where py >nul 2>nul
if %errorlevel%==0 (
    py run.py --host 127.0.0.1 --port 8000
    goto :end
)

echo [HATA] Python bulunamadi. Kurulum:
echo   python -m venv venv
echo   venv\Scripts\pip install -r requirements.txt

:end
pause
