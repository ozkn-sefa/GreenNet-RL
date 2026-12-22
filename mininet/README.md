# GreenNet-RL Final — Ölçekli (`1:6.75`) Mininet + OpenFlow 1.3 Doğrulama Paketi

Linux sanal makinede **`GreenNet-RL-Final`** içindeki saf PPO modelini (**`PPO Cont-27G-LowLat`**) gerçek **Mininet + Open vSwitch** paketleriyle çalıştırıp grafik, JSON ve CSV üretir.

## Ölçek Mantığı
* **Eğitim (İkiz):** `1000 Mbps` link | `1.5 – 27.0 Gbps` trafik (`54 Gbps` bisection'ın `%50`'si)
* **Mininet (VM):** `148.15 Mbps` link (`1000 / (27/4)`) | **`222 Mbps – 4.0 Gbps`** gerçek `iperf` trafiği (aynı `%` doluluk oranı → aynı core kararları)

## Hızlı Çalıştırma (Linux / Ubuntu VM)
```bash
cd GreenNet-RL-Final
chmod +x mininet/run_mininet_test.sh

# 1) Standart günlük eğri + ani düşüş/sıçrama (saf PPO, kalkan kapalı):
./mininet/run_mininet_test.sh

# 2) Gerçek Alibaba PAI 2020 test eğrisi ile:
PROFILE=alibaba ./mininet/run_mininet_test.sh

# 3) Hafif cooldown (erken kapatma koruması, örn. 6 sn) ile:
PROFILE=alibaba COOLDOWN=6.0 ./mininet/run_mininet_test.sh

# 4) Gerçek Linux tc bant genişliği sınırı ile (CPU uygunsa):
USE_TC=1 ./mininet/run_mininet_test.sh
```

> Not: Sanal ortam kullanıyorsanız başına `PYTHON=.venv/bin/python` ekleyin.

## Üretilen Çıktılar (`results/mininet_final/`)
* `mininet_final_verification.png` — 4 panelli grafik (Gerçek OVS Trafiği + 27G eşdeğeri, Aktif Core Switch vs OSPF 9/9, Analitik Güç `[SIMULATED_ENERGY]`, Gerçek Mininet Ping RTT ms & Paket Kaybı %)
* `mininet_final_results.json` — Özet metrikler (`corr_r`, tasarruf %, ping RTT/kayıp) ve tüm zaman serisi
* `mininet_final_trace.csv` — Excel / LaTeX için düz tablo
* `controller.log` — OpenFlow 1.3 controller günlüğü

