# GreenNet-RL 🌿

**Pekiştirmeli Öğrenme (RL) ile Enerji Duyarlı Akıllı Veri Merkezi ve SDN Trafik Optimizasyonu**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29+-green.svg)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.3+-blueviolet.svg)](https://stable-baselines3.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Local Pytest](https://img.shields.io/badge/Local%20Pytest-251%20passed-brightgreen.svg)]()

---

## İçindekiler
1. [Proje Hakkında](#1-proje-hakkında)
2. [Sistem Mimarisi, Hibrit Veri Merkezi Trafiği ve Matematiksel Model](#2-sistem-mimarisi-hibrit-veri-merkezi-trafiği-ve-matematiksel-model)
3. [Desteklenen Ağ Topolojileri](#3-desteklenen-ağ-topolojileri)
4. [Merkezi Yapılandırma (`config.json`) ve REV-05 Doğrulanmış Paketler](#4-merkezi-yapılandırma-configjson-ve-rev-05-doğrulanmış-paketler)
5. [Kurulum ve Hızlı Başlangıç Komutları](#5-kurulum-ve-hızlı-başlangıç-komutları)
6. [Doğrulanmış Unseen Test-Split Benchmark Sonuçları (`hybrid_dc`)](#6-doğrulanmış-unseen-test-split-benchmark-sonuçları-hybrid_dc)
7. [Akademik Sınırlar ve Bilinen Kısıtlar](#7-akademik-sınırlar-ve-bilinen-kısıtlar)
8. [Teknik Revizyon Günlüğü ve Mimari Dokümantasyon](#8-teknik-revizyon-günlüğü-ve-mimari-dokümantasyon)
9. [Proje Dizin Yapısı](#9-proje-dizin-yapısı)
10. [Lisans ve Atıf](#10-lisans-ve-atıf)

---

## 1. Proje Hakkında

**GreenNet-RL**, veri merkezi ağlarında (Data Center Networks - DCN) ve geniş alan omurga ağlarında (WAN / NSFNET) dinamik trafik dalgalanmalarına otonom uyum sağlayarak omurgadaki yedekli anahtarları hızlı uyanabilen bekleme moduna (8W Fast-Wake Standby) veya bağlantılarını düşük güç durumuna (IEEE 802.3az EEE/LPI) geçiren, bu sırada Hizmet Kalitesi (QoS: uçtan uca gecikme, paket kaybı, SLA ihlali) sınırlarını koruyan **Pekiştirmeli Öğrenme (Reinforcement Learning - RL)** tabanlı bir simülasyon ve SDN kontrol ortamıdır.

Klasik yönlendirme mekanizmaları (OSPF/ECMP), ağ trafiği düşük seviyelerdeyken dahi tüm omurga anahtarlarını tam kapasitede çalıştırarak enerji israfına yol açar. GreenNet-RL; **NetworkX** çok-yollu graf mimarisi, **Gymnasium** MDP ortamı, **Stable-Baselines3 (PPO ve DQN)** ajanları, nedensel (causal) **SafeFilter** güvenlik kalkanı, **SHA-256 doğrulamalı REV-05 model paketleri** ve saf Python **SDN PolicyBridge** katmanını bir araya getirerek enerji–QoS ödünleşimini sızıntısız (leakage-free) ampirik veri merkezi iş yükleri üzerinde çözer.

---

## 2. Sistem Mimarisi, Hibrit Veri Merkezi Trafiği ve Matematiksel Model

### A. Adım Döngüsü ve Nedensel Güvenlik Akışı (`RL-05`)

```mermaid
flowchart TD
    subgraph ControlLoop ["Nedensel Adım Döngüsü (Step Loop)"]
        Config["Merkezi config.json"] --> EnvInit["GreenNetworkEnv & PowerModel"]
        Bundle["REV-05 SHA-256 Bundle (PPO / DQN)"] --> Agent["GreenRLAgent + VecNormalize"]
        Agent -->|"Ham Eylem (requested_action)"| Filter{"Nedensel SafeFilter (RL-05)"}
        Telemetry["Geçmiş Telemetri (t ve t-1, t+1 sızıntısı yok)"] --> Filter
        Filter -->|"Güvenli"| AppliedAction["Uygulanan Eylem (applied_action)"]
        Filter -->|"Riskli (action_overridden=True)"| SafeUpgrade["Minimum Güçlü Güvenli Üst Eylem"]
        SafeUpgrade --> AppliedAction

        AppliedAction --> Routing["FlowRoutingEngine (ECMP / Aktif Alt-Graf)"]
        HybridTraffic["Hybrid DC Trafik (DCTCP / VL2 / FB_Hadoop + Alibaba Trace)"] --> Routing

        Routing --> QoS["QoS Metrikleri (Ağırlıklı Gecikme, Kayıp, SLA)"]
        AppliedAction --> PowerModel["Güç Modeli (140W Aktif / 8W Uyku + 350J Uyanma + EEE/LPI)"]

        QoS --> RewardEngine["GreenRewardEngine (Çok Amaçlı Ödül)"]
        PowerModel --> RewardEngine
        QoS --> NextObs["Yeni Gözlem (s_t+1)"]
        NextObs --> Agent
    end
```

### B. Ampirik Veri Merkezi Trafiği (`hybrid_dc`) ve Sızıntısız Bölme İzolasyonu

`src/data/dc_traffic_loader.py` ve `src/network/traffic.py`, harici veri indirmeye ihtiyaç duymadan (sıfır dış ağ bağımlılığıyla) yayımlanmış veri merkezi akış karakteristiğini ve küme zaman serilerini birleştirir:

- **Ağır Kuyruklu Ampirik Akış Boyutu CDF'leri:** Microsoft Web Search (`DCTCP_CDF`), Data Mining (`VL2_CDF`) ve Meta Hadoop (`FB_Hadoop_CDF`) dağılımlarından fare (mice) ve çok adımlı kalıcı fil (elephant) akışları örneklenir.
- **Küme Zaman Serisi Zarfları:** Alibaba (`pai_jobs`) tarzı günlük (diurnal) dalgalanma ve ani sıçrama (burst) zarfları (2.207 zaman dilimi) üzerinden gerçekçi yük değişimleri üretilir; isteğe bağlı yerel CSV/`tar.gz` iz dosyaları akış (streaming) modunda okunabilir.
- **Topolojiye Duyarlı Yerellik (Locality):** Fat-Tree topolojilerinde kabin içi (intra-rack), pod içi (intra-pod) ve podlar arası (inter-pod) trafik oranları gerçekçi veri merkezi yerellik matrisleriyle modellenir.
- **Sızıntısız (Leakage-Free) Train / Val / Test İzolasyonu:**
  - Kronolojik zaman serisi bölmesi `%70 Train (1.539 dilim)` / `%15 Val (329 dilim)` / `%15 Test (331 dilim)` oranlarıyla ve sınırlar arasında **`embargo_steps = 4`** güvenlik tamponuyla ayrılır.
  - Simülasyon tohumları kesişimsiz aralıklara kilitlenmiştir: **Train `[0, 50.000)`**, **Validation `[60.000, 70.000)`**, **Test `[70.000, 80.000)`**.
  - `diurnal_slope` (yük eğimi) özniteliği yalnızca geçmiş adımlardan (`t` ve `t-1`) hesaplanır; gelecekteki `t+1` talebine kesinlikle bakılmaz (`RL-05`).

### C. Çok Amaçlı Ödül Fonksiyonu (`GreenRewardEngine`)

`src/env/reward_engine.py` modülü enerji tasarrufunu maksimize ederken aşırı tahsisatı, gecikmeyi, paket kaybını ve kararsız anahtar geçişlerini cezalandırır:

$$
R_t = \left( R_{\text{energy}} - P_{\text{waste}} - P_{\text{delay}} - P_{\text{loss}} - P_{\text{congestion}} - P_{\text{switching}} - P_{\text{flapping}} - P_{\text{wakeup}} - P_{\text{port\_wakeup}} - P_{\text{override}} \right) \times \text{scale}
$$

- **Enerji Tasarrufu ($R_{\text{energy}}$):** Uyutulan core anahtar oranına göre pozitif ödül üretir (`energy_base_reward = 16.0`, `energy_weight = 2.5`).
- **Omurga İsraf / Eksiklik Cezası ($P_{\text{waste}}$):** Yalnızca omurga (`core-agg` / podlar arası) kullanımına duyarlıdır (`C9` düzeltmesi); alakasız kenar tıkanıklıkları aşırı core tahsisat cezasını (`waste_penalty_per_core = 3.5`) bastırmaz.
- **QoS Cezaları ($P_{\text{delay}}, P_{\text{loss}}, P_{\text{congestion}}$):** Trafik ağırlıklı ortalama gecikme, SLA gecikme aşımı (`sla_delay_ms_fattree = 3.5 ms`), paket kaybı (`sla_loss_rate = 0.01`, yani `%1.0`) ve darboğaz bağlantı sayısı üzerinden hesaplanır.
- **Geçiş ve Uyanma Cezaları ($P_{\text{switching}}, P_{\text{flapping}}, P_{\text{wakeup}}, P_{\text{port\_wakeup}}$):** Minimum bekleme süresinden (`min_dwell_steps = 3`) erken yapılan anahtar değişimlerini ve şasi/port uyanma enerjisini (`350.0 J` / `2.0 J`) cezalandırır.

### D. SafeFilter Güvenlik Mekanizması

`SafeFilter` (`src/env/green_network_env.py` ve `src/agents/safety.py`), ajanın önerdiği ham eylemin (`requested_action`) aktif ağ grafında bağlantı kopukluğu, aşırı doluluk (`safe_util_limit = 0.85`, `safety_headroom = 1.25`) veya SLA aşımı yaratıp yaratmayacağını mevcut nedensel durum üzerinden denetler. Eylem riskliyse minimum güç tüketen güvenli üst eyleme yükseltilir ve telemetride `action_overridden = True` olarak raporlanır.

---

## 3. Desteklenen Ağ Topolojileri

Merkezi `TopologyFactory` (`src/network/topology.py`) aşağıdaki üç doğrulanmış topolojiyi destekler (geçersiz topoloji adlarında sessiz geri dönüş yapılmaz, açık `ValueError` üretilir):

| Topoloji Anahtarı | Düğüm Yapısı | Katman Dağılımı | Bağlantı Sayısı | Varsayılan Kapasite | Kullanım Senaryosu |
|---|---|---|---|---|---|
| **`fattree_k4`** | 20 Switch, 16 Host (36 Düğüm) | 4 Core, 8 Aggregation, 8 Edge | 48 Yönsüz Bağlantı (32 omurga/pod + 16 host) | 1.000 Mbps / link (16 Gbps bisection) | Birincil DCN `hybrid_dc` eğitim, benchmark ve canlı web arenası |
| **`fattree_k6`** | 45 Switch, 54 Host (99 Düğüm) | 9 Core, 18 Aggregation, 18 Edge | 162 Yönsüz Bağlantı | 1.000 Mbps / link (54 Gbps bisection) | Büyük ölçekli DCN çok-yollu konsolidasyon ve ölçeklenebilirlik |
| **`nsfnet`** | 14 Switch, 14 Host (28 Düğüm) | 4 Core Transit, 4 Agg, 6 Edge | 35 Bağlantı (21 WAN omurga + 14 host) | 1.000 Mbps (`TopologyFactory`) | Geniş alan omurga ağı (WAN) topoloji ve yönlendirme doğrulaması |

---

## 4. Merkezi Yapılandırma (`config.json`) ve REV-05 Doğrulanmış Paketler

### A. Merkezi `config.json` (`src/config.py`)
Tüm fiziksel güç parametreleri, ortam sabitleri, ödül katsayıları, `SafeFilter` eşikleri, PPO/DQN hiperparametreleri ve veri bölmesi sınırları kök dizindeki `config.json` dosyasından dinamik (dosya değişiklik zamanı / `mtime` duyarlı) olarak yüklenir:
- **Güç Modeli (`power_model`):** `chassis_base_power_w = 140.0 W`, `switch_sleep_power_w = 8.0 W` (hızlı uyanan bekleme modu), `port_active_power_w = 12.0 W`, `port_lpi_power_w = 1.0 W`, `wakeup_energy_penalty_j = 350.0 J`, `wakeup_latency_s = 2.5 s`, `base_carbon_intensity_g_per_kwh = 420.0`.
- **Ortam ve SLA (`environment`):** `step_duration_s = 720.0 s`, `sla_delay_ms_fattree = 3.5 ms`, `sla_loss_rate = 0.01` (`%1.0`), `min_dwell_steps = 3`, `train_seed_limit = 50000`.
- **Ajanlar (`agents`):** `gamma = 0.98`, `learning_rate = 3e-4`, PPO (`n_steps = 256`, `batch_size = 64`, `ent_coef = 0.02`, `net_arch = [128, 128]`) ve DQN (`buffer_size = 10000`, `batch_size = 64`, `net_arch = [128, 128]`).

### B. REV-05 SHA-256 Checkpoint Paketleri (`src/agents/checkpoint_bundle.py`)
Model ağırlıkları tek başına ham `.zip` olarak yüklenmez; `save_sb3_bundle`, `verify_bundle` ve `promote_bundle` mekanizmasıyla atomik paketler halinde yönetilir:
- Her model paketi; SB3 ağırlık arşivini (`.zip`), yan bileşenlerini (PPO için `*_vecnormalize.pkl`, DQN için `*_replay_buffer.pkl`) ve kriptografik SHA-256 özetlerini içeren `*_metadata.json` manifestosunu bir arada doğrular.
- Topoloji, algoritma (`PPO`/`DQN`), gözlem/eylem uzayı boyutları, `green_mode` ve politika kökeni (`pure_ppo`, `pure_dqn`, `experimental_bc_ppo_hybrid`) yükleme anında zorunlu olarak denetlenir.
- Doğrulanmış bir paket bulunmadığında web sunucusu ve arena sahte RL metriği üretmez; durumu açıkça `rl_policy_loaded = False` ve `active_policy_type = "UNLOADED"` olarak bildirir (`RL-04` & `SEC-02`).

---

## 5. Kurulum ve Hızlı Başlangıç Komutları

### A. Sanal Ortam ve Kurulum (Windows PowerShell, Python 3.10–3.12)

```powershell
# 1. Depoyu klonlayın ve proje dizinine geçin
git clone https://github.com/ozkn-sefa/GreenNet-RL.git
cd GreenNet-RL

# 2. Sanal ortam oluşturun ve etkinleştirin
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Bağımlılıkları yükleyin
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### B. Tam Regresyon Test Paketi

```powershell
python -B -m pytest tests/ -q -p no:cacheprovider
```
- **Doğrulanmış Durum:** **`251 passed`** (`0 failed, 0 skipped`).

### C. Canlı Simülatör ve Web Telemetri Arenası (`SEC-02` Lifespan Uyumlu)

```powershell
python run.py --host 127.0.0.1 --port 8000
```
- Tarayıcıda `http://127.0.0.1:8000` adresini açarak doğrulanmış `models/ppo_green_agent_fattree_k4.zip` paketi ile OSPF referansının eşzamanlı canlı karşılaştırmasını (Head-to-Head Arena), bağlantı yüklerini ve enerji/karbon tasarrufunu izleyebilirsiniz.

### D. Docker ile Çalıştırma

Tüm 3 doğrulanmış topoloji (`fattree_k4`, `fattree_k6`, `nsfnet`) ve REV-05 SHA-256 paketleriyle tek komutta kapsayıcı içinde başlatmak için:

```powershell
docker compose up --build
```
- Kapsayıcı ayağa kalktığında web arayüzüne `http://127.0.0.1:8000` adresinden erişebilirsiniz.

### E. Tekrarlanabilir Deney ve Ablasyon Altyapısı (`REV-08`)

```powershell
# 1. Varsayılan güvenli Dry-Run (Deney matrisini, tohum izolasyonunu ve git SHA bilgisini doğrular)
python -B scripts/run_rev08_experiments.py

# 2. Hızlı sınırlandırılmış CPU Smoke doğrulaması (Eğitim + validasyon aday seçimi)
python -B scripts/run_rev08_experiments.py --smoke
```

---

## 6. Doğrulanmış Unseen Test-Split Benchmark Sonuçları (`hybrid_dc`)

`results/final_hybrid_dc_benchmark.json` çıktısına ait aşağıdaki sonuçlar, eğitim ve validasyon aşamalarında hiç görülmemiş **`test` bölmesi** (küresel iz indeksleri `[1876, 2207)`, test tohum aralığı `[70000, 80000)`, 4 trafik rejimi $\times$ 60 adım = **240 değerlendirme adımı**) üzerinde elde edilmiştir.

### A. Doğrulanmış REV-05 Model Paketleri (`models/`)
- **PPO (`fattree_k4`):** `models/ppo_green_agent_fattree_k4.zip` (`bundle_id = 0ea83a13270644479f2bb20d0240d294`, `pure_ppo`, `model + vecnormalize`, 30.208 adım eğitim, val-seçili checkpoint: `15.000`)
- **PPO (Varsayılan Arena Yolu):** `models/ppo_green_agent.zip` (`bundle_id = 20d21edcb8e842ad9156a92dbbb7f0bd`, `pure_ppo`, `model + vecnormalize`)
- **DQN (`fattree_k4`):** `models/dqn_green_agent_fattree_k4.zip` (`bundle_id = dbb227e23d3841af8705755ad54d6619`, `pure_dqn`, `model + replay_buffer`, 20.000 adım eğitim, val-seçili checkpoint: `5.000`)
- **SDN PolicyBridge Doğrulaması:** Hem PPO hem DQN paketleri için `all_plans_verified = True` (`low_load_action = 3`, `high_load_action = 6`).

### B. Toplam (Aggregate) Unseen Test Karşılaştırma Tablosu (4 Rejim, 240 Adım)

| Politika / Algoritma | Ort. Güç (W) | Toplam Enerji (kWh) | OSPF'e Göre Tasarruf (%) | Karbon Tasarrufu (kg CO₂) | Ort. Gecikme (ms) | P95 Gecikme (ms) | Paket Kaybı (%) | SLA İhlali (%) | Switch Toggles | SafeFilter Override (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **OSPF (Referans)** | 3191.69 | 153.200832 | %0.00 | 0.000000 | 14.238 | 31.097 | %22.4720 | %50.41 | 0 | %0.00 |
| **Static Heuristic** | 2989.10 | 143.490295 | %6.38 | 4.078426 | 15.342 | 35.850 | %24.4926 | %54.17 | 284 | %0.00 |
| **Threshold** | 2947.04 | 141.462298 | %7.96 | 4.930184 | 15.038 | 35.563 | %24.5697 | %56.25 | 94 | %0.00 |
| **PPO (Raw)** | 2989.90 | 143.535974 | %6.40 | 4.059240 | 15.137 | 35.342 | %23.8029 | %53.33 | 430 | %0.00 |
| **PPO + SafeFilter** | 3118.77 | 149.708855 | **%2.38** | **1.466630** | **14.367** | **32.072** | **%22.6591** | **%51.25** | 164 | %71.25 |
| **DQN (Raw)** | 3082.51 | 147.965152 | %3.57 | 2.198985 | 14.455 | 32.748 | %22.7580 | %53.33 | 96 | %0.00 |
| **DQN + SafeFilter** | 3122.39 | 149.879775 | **%2.27** | **1.394845** | **14.361** | **32.130** | **%22.6456** | **%51.25** | 102 | %15.83 |

### C. Rejim Bazlı Unseen Test Özeti (`PPO + SafeFilter` ve `DQN + SafeFilter` vs. `OSPF`)

| Test Rejimi (Seed) | Politika | Ort. Güç (W) | Tasarruf (%) | Ort. Gecikme (ms) | Paket Kaybı (%) | SLA İhlali (%) | Override (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Low_WebSearch`** (`70001`, 0.55x, `dctcp_web_search`) | OSPF | 3012.02 | %0.00 | 1.794 | %1.9957 | %3.33 | %0.00 |
| | PPO + SafeFilter | 2859.13 | **%5.06** | 1.840 | %2.0410 | %5.00 | %50.00 |
| | DQN + SafeFilter | 2861.41 | **%5.00** | 1.857 | %2.0218 | %5.00 | %35.00 |
| **`Normal_HybridDC`** (`70002`, 1.00x, `hybrid_dc`) | OSPF | 3089.51 | %0.00 | 4.310 | %7.1417 | %50.00 | %0.00 |
| | PPO + SafeFilter | 3032.43 | **%1.84** | 4.529 | %7.3432 | %51.67 | %78.33 |
| | DQN + SafeFilter | 3036.80 | **%1.70** | 4.543 | %7.7620 | %51.67 | %16.67 |
| **`Heavy_DataMining`** (`70003`, 1.65x, `vl2_data_mining`) | OSPF | 3116.01 | %0.00 | 7.768 | %15.9359 | %48.33 | %0.00 |
| | PPO + SafeFilter | 3034.31 | **%2.62** | 8.020 | %16.4373 | %48.33 | %70.00 |
| | DQN + SafeFilter | 3042.16 | **%2.37** | 7.967 | %15.9839 | %48.33 | %10.00 |
| **`Burst_HybridDC`** (`70004`, 2.10x + Burst, `hybrid_dc`) | OSPF | 3549.20 | %0.00 | 43.078 | %64.8148 | %100.00 | %0.00 |
| | PPO + SafeFilter | 3549.20 | **%0.00** | **43.078** | **%64.8148** | %100.00 | %86.67 |
| | DQN + SafeFilter | 3549.20 | **%0.00** | **43.078** | **%64.8148** | %100.00 | %1.67 |

> [!NOTE]
> **Analitik Bulgular:**
> - **Güvenli Enerji Konsolidasyonu:** Kural tabanlı `Static Heuristic` ve `Threshold` ajanları kontrolsüz anahtar kapattıkları için toplam paket kaybını `%24.49–%24.57` ve SLA ihlalini `%54.17–%56.25` seviyesine yükseltirken; **`PPO + SafeFilter`** ve **`DQN + SafeFilter`** politikaları gecikmeyi (`14.36 ms` vs OSPF `14.24 ms`) ve paket kaybını (`%22.65` vs OSPF `%22.47`) OSPF referans çizgisinde tutarak düşük yükte **`%5.00–%5.06`**, genel ortalamada **`%2.27–%2.38`** net enerji tasarrufu sağlamıştır.
> - **Burst Anında Sıfır Ek Kayıp:** `Burst_HybridDC` (2.10x yoğunluk + ani sıçrama) rejiminde `PPO + SafeFilter` ve `DQN + SafeFilter`, tüm omurga çekirdeklerini tam kapasiteye açarak OSPF ile birebir aynı gecikme (`43.078 ms`) ve paket kaybı (`%64.8148`) değerini yakalamış, **sıfır ek paket kaybı** üretmiştir.

---

## 7. Akademik Sınırlar ve Bilinen Kısıtlar

1. **Analitik Güç ve Karbon Simülasyonu:** Tüm güç (W), enerji (kWh), geçiş enerjisi (`350 J` şasi uyanma, `2 J` port uyanma) ve karbon (`420 gCO₂/kWh`) değerleri IEEE 802.3az EEE/LPI ve hızlı bekleme (8W standby) literatür varsayımlarına dayalı analitik çıktılardır; fiziksel donanım wattmetresiyle ölçülmemiştir.
2. **Ağır Kuyruklu Fil Akışlarında Kenar Kapasite Doyumu:** Ağır kuyruklu veri merkezi CDF'lerinde (`DCTCP`, `VL2`) aynı 1 Gbps kenar/sunucu bağlantısına çakışan kalıcı fil akışları, tüm omurga çekirdekleri açıkken dahi (OSPF referansında `Low_WebSearch` içinde `%1.9957`, `Burst_HybridDC` içinde `%64.8148` kayıp) fiziksel erişim portu doyumu yaratır. Bu kayıp omurga uyutma kararlarından bağımsız fiziksel kapasite sınırıdır.
3. **Eğitim Bütçesi ve Ölçekleme:** Mevcut doğrulanmış paketler yerel CPU üzerinde (`fattree_k4`, PPO `30.208` adım, DQN `20.000` adım) yakınsatılmıştır. `fattree_k6` ve `nsfnet` topolojileri ortam, yönlendirme ve test paketinde tam doğrulanmış olup uzun süreli üretim eğitimleri `scripts/run_rev08_experiments.py` protokolüyle yürütülmeye hazırdır.

---

## 8. Teknik Revizyon Günlüğü ve Mimari Dokümantasyon

- 🔗 **[ARCHITECTURE.md — Modüler Sistem, SDN ve Güvenlik Mimarisi](ARCHITECTURE.md)**
- 🔗 **[REVISION_LOG.md — Ayrıntılı Teknik Revizyon ve Deney Geçmişi](REVISION_LOG.md)**

Son tamamlanan revizyon kilometre taşları:
- **REV-05 (`024-A/B/C`):** SHA-256 doğrulamalı multi-file checkpoint bundle altyapısı, politika kökeni (`policy_origin`) koruması, RNG izolasyonu (`RL-06`) ve Fat-Tree `k=4` omurga israf cezası (`RL-08` / `C9`) düzeltmeleri.
- **REV-06 (`RL-05` & `BLOCKER-3` Kapanışı):** Nedensel `SafeFilter` zamanlama hizalaması ve standart override telemetrisi.
- **REV-07 & Paket B1 (`CC-01..CC-06` & `BLOCKER-4` Kapanışı):** Modüler `FlowRoutingEngine` / `GreenRewardEngine` ayrıştırması, eski SNDlib Abilene kalıntılarının temizlenmesi ve tüm hiperparametrelerin merkezi `config.json` (`src/config.py`) dosyasına bağlanması.
- **Paket B2 & Adım 1 (`RL-01` & `RL-07` Kapanışı):** Ampirik `hybrid_dc` trafik yükleyicisi, sızıntısız `embargo_steps=4` bölme izolasyonu, doğrulanmış PPO/DQN REV-05 model paketlerinin eğitimi, `PolicyBridge` ve canlı ASGI web arenası doğrulaması (`251/251` pytest).

---

## 9. Proje Dizin Yapısı

```text
GreenNet-RL/
├── config.json                        # Merkezi güç, ortam, ödül, SafeFilter, RL ve split yapılandırması
├── run.py                             # Canlı simülatör ve FastAPI web sunucusu giriş noktası
├── requirements.txt                   # Python paket bağımlılıkları
├── README.md                          # Ana proje, kurulum ve doğrulanmış benchmark dokümanı
├── ARCHITECTURE.md                    # Modüler yazılım, SDN ve güvenlik mimarisi
├── REVISION_LOG.md                    # Kronolojik mühendislik ve deney kayıt günlüğü
├── src/
│   ├── config.py                      # mtime-duyarlı merkezi config.json yükleyici ve doğrulayıcı
│   ├── metrics.py                     # Birleşik enerji, karbon ve trafik ağırlıklı QoS metrik motoru
│   ├── data/
│   │   ├── dc_traffic_loader.py       # DCTCP/VL2/FB_Hadoop CDF, Alibaba küme izi ve embargo split yükleyici
│   │   └── __init__.py
│   ├── network/
│   │   ├── topology.py                # FatTree (k=4, k=6), NSFNET ve merkezi TopologyFactory
│   │   ├── traffic.py                 # Sentetik ve hybrid_dc trafik/yerellik üreticisi
│   │   └── power_model.py             # 8W hızlı bekleme, 350J uyanma, IEEE 802.3az EEE/LPI güç modeli
│   ├── env/
│   │   ├── green_network_env.py       # Gymnasium MDP ortamı ve nedensel SafeFilter entegrasyonu
│   │   ├── routing_engine.py          # FlowRoutingEngine (ECMP yönlendirme, darboğaz ve gecikme hesabı)
│   │   └── reward_engine.py           # GreenRewardEngine (çok amaçlı ödül ve ceza ayrıştırması)
│   ├── agents/
│   │   ├── checkpoint_bundle.py       # REV-05 SHA-256 doğrulamalı atomik model paketi yöneticisi
│   │   ├── rl_agent.py                # GreenRLAgent (PPO/DQN, GreenDCNFeaturesExtractor, provenance)
│   │   ├── hybrid_dc_pipeline.py      # Sızıntısız hybrid_dc eğitim, val seçimi ve unseen test hattı
│   │   ├── safety.py                  # SafeAgent sarmalayıcısı ve güvenlik telemetrisi
│   │   ├── baselines.py               # OSPF, StaticHeuristic ve ThresholdLoad referans ajanları
│   │   ├── live_trainer.py            # Canlı eğitim ve kilit korumalı durum yöneticisi
│   │   └── evaluate.py                # İstatistiksel güven aralığı ve karşılaştırma yardımcıları
│   ├── sdn/
│   │   ├── policy_bridge.py           # Doğrulanmış RL paketlerinden saf Python OpenFlow plan üretici
│   │   ├── controller.py              # Ryu / OpenFlow 1.3 uyumlu yeşil SDN denetleyici
│   │   └── mininet_exporter.py        # Mininet topoloji ve test betiği dışa aktarıcısı
│   └── web/
│       ├── server.py                  # SEC-02 lifespan, kilit ve geri-alma korumalı FastAPI sunucusu
│       └── static/                    # Canlı Head-to-Head Arena arayüzü (index.html, app.js, styles.css)
├── scripts/
│   ├── run_rev08_experiments.py       # REV-08 tekrarlanabilir deney ve ablasyon çalıştırıcısı
│   ├── train_pilot_fattree_k4.py      # Fat-Tree k=4 kontrollü pilot eğitim betiği
│   ├── benchmark.py                   # Topoloji ve politika karşılaştırma betiği
│   └── benchmark_k6.py                # Fat-Tree k=6 ölçekleme benchmark betiği
├── tests/                             # 251 birim, entegrasyon, güvenlik ve regresyon testi
├── models/                            # SHA-256 doğrulamalı REV-05 PPO/DQN paketleri ve metadata JSON'ları
└── results/
    └── final_hybrid_dc_benchmark.json # Sızıntısız unseen test-split resmi benchmark sonuçları
```

---

## 10. Lisans ve Atıf

Bu proje akademik araştırma ve eğitim amaçlı geliştirilmiş bir açık kaynak yeşil ağ optimizasyonu prototipidir. Ampirik akış boyutu dağılımları yayımlanmış veri merkezi trafik literatürüne (Alizadeh et al. DCTCP, Greenberg et al. VL2, Roy et al. Facebook Data Center Network) ve Alibaba küme iş yükü zarf istatistiklerine dayanmaktadır.
