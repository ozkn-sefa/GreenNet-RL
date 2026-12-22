@echo off
chcp 65001 >nul
echo ============================================================
echo   GreenNet-RL Final — Fat-Tree k=6 (1 Gbps Full-Duplex)
echo   Varsayilan Model: PPO Cont-27G-LowLat (Tablosuz/Kalkansiz)
echo ============================================================
cd /d "%~dp0"
if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" run.py --host 127.0.0.1 --port 8000
) else if exist "..\venv\Scripts\python.exe" (
    "..\venv\Scripts\python.exe" run.py --host 127.0.0.1 --port 8000
) else (
    python run.py --host 127.0.0.1 --port 8000
)
pause

