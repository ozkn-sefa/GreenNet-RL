@echo off
chcp 65001 >nul
echo ============================================================
echo   GreenNet-RL Final — Coklu-Seed PPO vs DQN Egitimi
echo   Fat-Tree k=6 (1 Gbps Full-Duplex, Kalkansiz / Tablosuz)
echo ============================================================
cd /d "%~dp0"
if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" scripts\train_multiseed_compare.py --algos PPO DQN --seeds 42 101 202 --timesteps 48000 %*
) else if exist "..\venv\Scripts\python.exe" (
    "..\venv\Scripts\python.exe" scripts\train_multiseed_compare.py --algos PPO DQN --seeds 42 101 202 --timesteps 48000 %*
) else (
    python scripts\train_multiseed_compare.py --algos PPO DQN --seeds 42 101 202 --timesteps 48000 %*
)
pause

