#!/usr/bin/env bash
# Tek komutla GreenNet-RL Final coklu-seed PPO vs DQN egitimi ve 4 senaryolu degerlendirme.
# Kullanim:
#   chmod +x egit_modeller.sh
#   ./egit_modeller.sh
# Opsiyonel:
#   ALGOS="PPO DQN" SEEDS="42 101 202" TIMESTEPS=48000 BURST_PROB=0.0 ./egit_modeller.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
ALGOS="${ALGOS:-PPO DQN}"
SEEDS="${SEEDS:-42 101 202}"
TIMESTEPS="${TIMESTEPS:-48000}"
BURST_PROB="${BURST_PROB:-0.0}"
REWARD_PROFILE="${REWARD_PROFILE:-lowlat}"

"$PYTHON" scripts/train_multiseed_compare.py \
  --algos $ALGOS \
  --seeds $SEEDS \
  --timesteps "$TIMESTEPS" \
  --burst-prob "$BURST_PROB" \
  --reward-profile "$REWARD_PROFILE" \
  "$@"

