@echo off
chcp 65001 >nul
echo ============================================================
echo   GreenNet-RL Final — Gercek Veri (Alibaba PAI 2020) Testi
echo ============================================================
cd /d "%~dp0"
if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" scripts\verify_real_trace_final.py
) else if exist "..\venv\Scripts\python.exe" (
    "..\venv\Scripts\python.exe" scripts\verify_real_trace_final.py
) else (
    python scripts\verify_real_trace_final.py
)
pause

