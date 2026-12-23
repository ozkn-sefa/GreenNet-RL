@echo off
cd /d "%~dp0"
echo ============================================================
echo   GreenNet-RL Final - Coklu-Seed PPO vs DQN Egitimi
echo   Fat-Tree k=6 (1 Gbps Full-Duplex, Kalkansiz / Tablosuz)
echo ============================================================

if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" scripts\train_multiseed_compare.py --algos PPO DQN --seeds 42 101 202 --timesteps 48000 %*
    goto :end
)
if exist "..\venv\Scripts\python.exe" (
    "..\venv\Scripts\python.exe" scripts\train_multiseed_compare.py --algos PPO DQN --seeds 42 101 202 --timesteps 48000 %*
    goto :end
)
if exist "..\GreenNet-RL-Final1\venv\Scripts\python.exe" (
    "..\GreenNet-RL-Final1\venv\Scripts\python.exe" scripts\train_multiseed_compare.py --algos PPO DQN --seeds 42 101 202 --timesteps 48000 %*
    goto :end
)
where python >nul 2>nul
if %errorlevel%==0 (
    python scripts\train_multiseed_compare.py --algos PPO DQN --seeds 42 101 202 --timesteps 48000 %*
    goto :end
)
where py >nul 2>nul
if %errorlevel%==0 (
    py scripts\train_multiseed_compare.py --algos PPO DQN --seeds 42 101 202 --timesteps 48000 %*
    goto :end
)

echo [HATA] Python bulunamadi. Kurulum:
echo   python -m venv venv
echo   venv\Scripts\pip install -r requirements.txt

:end
pause
