#!/usr/bin/env bash
# Tek komutla Linux sanal makinede GreenNet-RL Final (1:6.75 olcekli) Mininet dogrulamasi.
# Kullanim:
#   chmod +x mininet/run_mininet_test.sh
#   ./mininet/run_mininet_test.sh
#
# Opsiyonel degiskenler:
#   PROFILE=diurnal|alibaba   (varsayilan: diurnal)
#   MODEL=lowlat|eco          (varsayilan: lowlat)
#   MAX_GBPS=4.0              (varsayilan: 4.0 -> link BW=148.15 Mbps)
#   COOLDOWN=0.0              (varsayilan: 0.0 = saf PPO; orn. 6.0 = erken kapatma korumasi)
#   USE_TC=0|1                (varsayilan: 0 = dusuk CPU)
#   PYTHON=.venv/bin/python   (varsayilan: python3)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -z "${PYTHON:-}" ]; then
  for cand in \
    "$ROOT/.venv/bin/python" \
    "$ROOT/venv/bin/python" \
    "$ROOT/../.venv/bin/python" \
    "$ROOT/../profesyonel yazılım uygulamaları/.venv/bin/python"; do
    if [ -x "$cand" ]; then
      PYTHON="$cand"
      break
    fi
  done
  PYTHON="${PYTHON:-python3}"
fi
PROFILE="${PROFILE:-diurnal}"
MODEL="${MODEL:-lowlat}"
MAX_GBPS="${MAX_GBPS:-4.0}"
COOLDOWN="${COOLDOWN:-0.0}"
USE_TC="${USE_TC:-0}"
PHASE_DUR="${PHASE_DUR:-8}"

if [ "$MODEL" = "eco" ]; then
  MODEL_PATH="$ROOT/models/continuous_k6_27g/ppo_cont_27g.zip"
else
  MODEL_PATH="$ROOT/models/cont27g_lowlat/ppo_cont27g_lowlat.zip"
fi

BW_MBPS="$("$PYTHON" -c "print(round(1000.0 / (27.0 / float('$MAX_GBPS')), 2))")"
OUT_DIR="${OUT_DIR:-$ROOT/results/mininet_final}"
mkdir -p "$OUT_DIR"
TELEMETRY="$OUT_DIR/live_telemetry.json"
rm -f "$TELEMETRY"

if command -v os-ken-manager >/dev/null 2>&1; then
  CTRL_CMD=(os-ken-manager mininet/ryu_final_controller.py)
elif [ -x "$(dirname "$PYTHON")/os-ken-manager" ]; then
  CTRL_CMD=("$(dirname "$PYTHON")/os-ken-manager" mininet/ryu_final_controller.py)
elif command -v ryu-manager >/dev/null 2>&1; then
  CTRL_CMD=(ryu-manager mininet/ryu_final_controller.py)
elif [ -x "$(dirname "$PYTHON")/ryu-manager" ]; then
  CTRL_CMD=("$(dirname "$PYTHON")/ryu-manager" mininet/ryu_final_controller.py)
else
  CTRL_CMD=("$PYTHON" mininet/ryu_final_controller.py)
fi

echo "[*] GreenNet-RL Final | python=$PYTHON | profile=$PROFILE | model=$MODEL | max=${MAX_GBPS} Gbps | link=${BW_MBPS} Mbps | cooldown=${COOLDOWN}s"

# 1) Once eski Mininet/OVS kalintilarini ve iperf sureclerini temizle (controller baslamadan!)
echo "[*] Eski Mininet/OVS oturumlari temizleniyor..."
sudo pkill -9 -x iperf >/dev/null 2>&1 || true
sudo mn -c >/dev/null 2>&1 || true

# 2) Simdi OpenFlow 1.3 PPO controller'i baslat
PYTHONPATH="$ROOT" \
GREENNET_MODE="RL" \
GREENNET_MODEL="$MODEL_PATH" \
GREENNET_LINK_BW_MBPS="$BW_MBPS" \
GREENNET_COOLDOWN_S="$COOLDOWN" \
GREENNET_TELEMETRY_FILE="$TELEMETRY" \
"${CTRL_CMD[@]}" >"$OUT_DIR/controller.log" 2>&1 &
CTRL_PID=$!

cleanup() {
  echo "[*] Controller kapatiliyor (PID=$CTRL_PID)..."
  kill "$CTRL_PID" >/dev/null 2>&1 || true
  wait "$CTRL_PID" >/dev/null 2>&1 || true
}
trap cleanup EXIT

# Controller hazir olana kadar bekle (PyTorch + PPO yuklenmesi ~3-6 sn)
for _ in $(seq 1 20); do
  if ! kill -0 "$CTRL_PID" >/dev/null 2>&1; then
    echo "[!] Controller baslatilamadi! Log ($OUT_DIR/controller.log):"
    cat "$OUT_DIR/controller.log"
    exit 1
  fi
  if grep -q "ready |" "$OUT_DIR/controller.log" 2>/dev/null; then
    break
  fi
  sleep 1
done

TC_FLAG=""
if [ "$USE_TC" = "1" ]; then
  TC_FLAG="--use-tc"
fi

sudo "$PYTHON" mininet/validate_scaled_mininet.py \
  --profile "$PROFILE" \
  --max-gbps "$MAX_GBPS" \
  --bw "$BW_MBPS" \
  --phase-dur "$PHASE_DUR" \
  --telemetry "$TELEMETRY" \
  --out-dir "$OUT_DIR" \
  $TC_FLAG

sudo chown -R "$(id -u):$(id -g)" "$OUT_DIR" >/dev/null 2>&1 || true

echo ""
echo "[+] Bitti! Ciktilar: $OUT_DIR/"
ls -lh "$OUT_DIR/mininet_final_verification.png" "$OUT_DIR/mininet_final_results.json" "$OUT_DIR/mininet_final_trace.csv"

