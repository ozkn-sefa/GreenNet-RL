# GreenNet-RL 🌿

**Pekiştirmeli Öğrenme (PPO/DQN) ve Nedensel Güvenlik Kalkanı (`SafeFilter`) ile Enerji ve Karbon Duyarlı Veri Merkezi Ağ Optimizasyonu**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
[![PyTorch & SB3](https://img.shields.io/badge/PyTorch%202.0%2B%20%7C%20SB3%202.3%2B-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![Tests: 255/255 Passing](https://img.shields.io/badge/Pytest-255%2F255%20Passing-10B981?logo=pytest&logoColor=white)](.github/workflows/ci.yml)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![REV-05 SHA-256 Verified](https://img.shields.io/badge/Bundles-REV--05%20SHA--256%20Verified-059669)](src/agents/checkpoint_bundle.py)
[![Branch: RL_v3](https://img.shields.io/badge/Branch-RL__v3-6366F1)](https://github.com/ozkn-sefa/GreenNet-RL/tree/RL_v3)
[![License: Academic Prototype](https://img.shields.io/badge/License-Academic%20Prototype-F59E0B)](#16-lisans-katkı-ve-iletişim)

**GreenNet-RL**, veri merkezi ağlarında (`Fat-Tree k=4`, `Fat-Tree k=6`) ve geniş alan omurga ağlarında (`NSFNET`) dinamik trafik dalgalanmalarına uyum sağlayarak Hizmet Kalitesi (QoS: uçtan uca gecikme $\le 3.5\text{ ms}$, paket kaybı $\le \%1.0$) sınırlarını koruyup yedekli omurga anahtarlarını düşük güç bekleme moduna (`8 W` Fast-Wake Standby) ve portlarını **IEEE 802.3az EEE/LPI** durumuna geçiren açık kaynaklı bir Pekiştirmeli Öğrenme (RL) simülasyon, değerlendirme ve SDN kontrol platformudur.

---

## İçindekiler
1. [Temel Özellikler ve Katkılar](#1-temel-özellikler-ve-katkılar)
2. [Kurulum (Installation)](#2-kurulum-installation)
3. [Kullanım (Usage)](#3-kullanım-usage)
4. [Dizin Yapısı (Project Structure)](#4-dizin-yapısı-project-structure)
5. [Mimari Genel Bakış](#5-mimari-genel-bakış)
6. [Yapılandırma ve Ortam Değişkenleri](#6-yapılandırma-ve-ortam-değişkenleri)
7. [Test ve Kalite Kontrolleri](#7-test-ve-kalite-kontrolleri)
8. [Dağıtım ve Operasyonel Notlar](#8-dağıtım-ve-operasyonel-notlar)
9. [Araştırma Problemi ve Metodoloji](#9-araştırma-problemi-ve-metodoloji)
10. [Veri Setleri ve Ön İşleme](#10-veri-setleri-ve-ön-işleme)
11. [Deneysel Kurulum ve Hiperparametreler](#11-deneysel-kurulum-ve-hiperparametreler)
12. [Sonuçlar, İstatistiksel Karşılaştırmalar ve Sınırlılıklar](#12-sonuçlar-istatistiksel-karşılaştırmalar-ve-sınırlılıklar)
13. [Tekrarlanabilirlik (Reproducibility)](#13-tekrarlanabilirlik-reproducibility)
14. [Atıf (Citation) ve Akademik Kaynakça](#14-atıf-citation-ve-akademik-kaynakça)
15. [İlgili Raporlar ve Teknik Günlükler](#15-ilgili-raporlar-ve-teknik-günlükler)
16. [Lisans, Katkı ve İletişim](#16-lisans-katkı-ve-iletişim)

---

## 1. Temel Özellikler ve Katkılar

* **Enerji Duyarlı Dinamik Yönlendirme ve Uyku/EEE Yönetimi:** Omurga şasi derin-uyku / hızlı bekleme (`140 W` aktif $\rightarrow$ `8 W` standby, `350 J` / `2.5 s` uyanma maliyeti), bağlantı kapatma (`0 W`) ve **IEEE 802.3az EEE/LPI** (`12 W` aktif $\leftrightarrow$ `1 W` LPI) mekanizmalarını tek bir analitik güç motorunda (`src/network/power_model.py`) birleştirir.
* **Çoklu RL Ajanı Desteği (`PPO` & `DQN`):** Stable-Baselines3 tabanlı **PPO** (`VecNormalize` destekli) ve **DQN** (`replay_buffer` devamlılığı destekli) ajanlarını ortak `GreenRLAgent` (`src/agents/rl_agent.py`) arayüzünde eğitir, değerlendirir ve karşılaştırır.
* **Nedensel Güvenlik Kalkanı (`SafeFilter` — `RL-05`):** Ajanın ham eylemini (`requested_action`) ağa uygulamadan önce yalnızca geçmiş/mevcut telemetriyle (`t` ve `t-1`, sıfır `t+1` sızıntısı) doğrulayan deterministik kapasite ve ulaşılabilirlik kalkanı sağlar (`src/env/green_network_env.py`, `src/agents/safety.py`).
* **Kriptografik REV-05 Model Paketleme (`save_sb3_bundle` / `verify_bundle`):** Model arşivini (`.zip`), yan durum dosyalarını (`_vecnormalize.pkl`, `_replay_buffer.pkl`) ve **SHA-256** özet manifestosunu (`_metadata.json`) atomik ve fail-closed doğrulamayla yönetir (`src/agents/checkpoint_bundle.py`).
* **Saf Python SDN Köprüsü (`PolicyBridge`):** Harici ağ simülatörü bağımlılığı olmaksızın doğrulanmış RL paketlerinden OpenFlow 1.3 port/akış güç planları üretir ve doğrular (`src/sdn/policy_bridge.py`).
* **Çoklu Topoloji Desteği (`TopologyFactory`):** `fattree_k4` (20 switch, 16 host), `fattree_k6` (45 switch, 54 host) ve `nsfnet` (14 router, 14 host) topolojilerinin tamamı doğrulanmış REV-05 PPO paketleriyle çalışır (`src/network/topology.py`).
* **Ampirik Hibrit Veri Merkezi İş Yükü (`hybrid_dc`):** Yayımlanmış **DCTCP**, **VL2** ve **FB_Hadoop** ağır kuyruklu akış boyutu CDF'leri ile **Alibaba clusterdata** (`pai_jobs`, `genai_qps`, `lora_requests` veya sıfır indirmeli `alibaba_envelope`) zaman serilerini sızıntısız `embargo_steps = 4` bölmesiyle birleştirir (`src/data/dc_traffic_loader.py`).
* **Opsiyonel Karbon Duyarlı Ödül Uzantısı:** `config.json` içinden etkinleştirilebilen, varsayılan olarak kapalı (`carbon_aware_enabled: false`, geriye dönük bit-düzeyinde özdeş) şebeke karbon yoğunluğu çarpanı (`src/env/reward_engine.py`).

---

## 2. Kurulum (Installation)

Depoda bağımlılıklar **`requirements.txt`** dosyasında tanımlıdır (`pyproject.toml` veya `environment.yml` bulunmamaktadır). Konteyner kurulumu için **`Dockerfile`** ve **`docker-compose.yml`** mevcuttur.

### A. Yerel Python Sanal Ortamı (Python 3.12 Önerilir)

`requirements.txt` dosyası `gymnasium>=0.29.0`, `stable-baselines3>=2.3.0`, `torch>=2.0.0`, `networkx>=3.2.0`, `numpy>=1.24.0,<2.0.0`, `scipy>=1.10.0`, `pandas>=2.2.0`, `matplotlib>=3.8.0`, `fastapi>=0.110.0`, `uvicorn>=0.28.0`, `websockets>=12.0` ve `pydantic>=2.6.0` paketlerini gerektirir.

**Windows (PowerShell):**
```powershell
git clone -b RL_v3 https://github.com/ozkn-sefa/GreenNet-RL.git
cd GreenNet-RL

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install pytest
```

**Linux / macOS:**
```bash
git clone -b RL_v3 https://github.com/ozkn-sefa/GreenNet-RL.git
cd GreenNet-RL

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install pytest
```

### B. Docker ile Tek Komut Kurulum

```bash
docker compose up --build
```
`Dockerfile` (`python:3.12-slim`) tüm bağımlılıkları `--no-cache-dir` ile kurar, `config.json`, `run.py`, `src/` ve önceden doğrulanmış `models/` paketlerini kopyalar ve `8000` portunda web arayüzünü başlatır.

---

## 3. Kullanım (Usage)

Aşağıdaki tüm komutlar ve CLI bayrakları doğrudan ilgili Python betiklerinden doğrulanmıştır.

### A. Canlı Simülatör ve Web Telemetri Paneli (`run.py`)

```powershell
# Yerel arayüzde başlat (tarayıcıyı otomatik açar -> http://127.0.0.1:8000)
python run.py --host 127.0.0.1 --port 8000

# Tarayıcıyı otomatik açmadan veya yerel ağa (LAN) açık başlat
python run.py --host 0.0.0.0 --port 8000 --no-browser
```

### B. Eğitim, Deney ve Kıyaslama (CLI)

```powershell
# 1. Standart RL eğitimi (scripts/train.py)
python -B scripts/train.py --algo PPO --topology fattree_k4 --timesteps 25000 --device cpu --vec-normalize --save-path models/custom_ppo.zip

# 2. Fat-Tree k=4 kontrollü pilot smoke testi (2048 adım)
python -B scripts/train_pilot_fattree_k4.py --smoke-test --device cpu

# 3. REV-08 tekrarlanabilir deney matrisi (varsayılan güvenli Dry-Run planı)
python -B scripts/run_rev08_experiments.py

# 4. REV-08 sınırlandırılmış CPU smoke değerlendirmesi
python -B scripts/run_rev08_experiments.py --smoke

# 5. Topoloji kıyaslama betikleri (Fat-Tree k=4 ve k=6)
python -B scripts/benchmark.py
python -B scripts/benchmark_k6.py

# 6. Yayın kalitesinde 300-DPI figürler ve 6 sayfalık PDF raporu üretimi
python -B scripts/generate_final_figures.py --input results/final_hybrid_dc_benchmark.json --out-dir results/figures
python -B scripts/generate_objective_benchmark_pdf.py --stats results/objective_benchmark_stats.json --out results/GreenNet_RL_Objektif_Karsilastirma_Raporu.pdf
```

### C. Python API Kullanım Örneği (Doğrulanmış REV-05 Paket + `SafeAgent`)

```python
from src.agents.checkpoint_bundle import verify_bundle
from src.agents.rl_agent import GreenRLAgent
from src.agents.safety import SafeAgent
from src.env.green_network_env import GreenNetworkEnv

bundle_path = "models/ppo_green_agent_fattree_k4.zip"
meta = verify_bundle(bundle_path, require_metadata=True)
print("Verified bundle_id:", meta["bundle"]["bundle_id"])

env = GreenNetworkEnv(
    topology_type="fattree_k4",
    traffic_source="hybrid_dc",
    traffic_split="test",
    max_steps_per_episode=60,
)
rl_agent = GreenRLAgent(
    env=env,
    algo="PPO",
    model_path=bundle_path,
    use_shield=False,
    auto_load=False,
    device="cpu",
)
safe_agent = SafeAgent(rl_agent, env)

obs, _ = env.reset(seed=70001, options={"intensity": 0.55, "profile": "dctcp_web_search"})
for _ in range(10):
    action = safe_agent.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

print(
    f"Power={info['total_power_w']:.1f}W | Saving={info['net_sleep_savings_percent']:.2f}% | "
    f"Delay={info['avg_delay_ms']:.2f}ms | Loss={info['packet_loss_percent']:.2f}%"
)
```

---

## 4. Dizin Yapısı (Project Structure)

```text
GreenNet-RL/
├── .github/workflows/ci.yml               # GitHub Actions (ubuntu-latest, Python 3.12, pytest CI)
├── config.json                            # Merkezi güç, ortam, ödül, karbon, güvenlik, ajan ve split ayarları
├── Dockerfile                             # python:3.12-slim üretim konteyner imajı (HEALTHCHECK dahil)
├── docker-compose.yml                     # Tek komutluk Docker Compose servisi (8000:8000)
├── requirements.txt                       # Python bağımlılık listesi
├── run.py                                 # FastAPI simülatör ve canlı web paneli başlatıcı
├── README.md                              # Ana profesyonel ve akademik proje dokümantasyonu
├── ARCHITECTURE.md                        # Katmanlı yazılım, SDN ve SEC-02 eşzamanlılık mimarisi
├── REVISION_LOG.md                        # Kronolojik mühendislik ve deney günlüğü (Bölüm 1–20)
├── src/
│   ├── config.py                          # mtime-duyarlı merkezi config.json yükleyici
│   ├── metrics.py                         # Birleşik enerji (J/kWh), karbon (kg CO2) ve ağırlıklı QoS motoru
│   ├── data/
│   │   ├── dc_traffic_loader.py           # DCTCP/VL2/FB_CDF, Alibaba clusterdata akış okuyucuları & embargo split
│   │   └── __init__.py
│   ├── network/
│   │   ├── topology.py                    # FatTreeTopology (k=4, k=6), NSFNETTopology ve TopologyFactory
│   │   ├── traffic.py                     # Sentetik ve hybrid_dc trafik + kabin/pod yerelliği (LocalityConfig)
│   │   └── power_model.py                 # SwitchPowerProfile & NetworkPowerModel (8W standby + IEEE 802.3az EEE)
│   ├── env/
│   │   ├── green_network_env.py           # Gymnasium MDP ortamı, nedensel SafeFilter ve yerel RNG izolasyonu
│   │   ├── routing_engine.py              # FlowRoutingEngine (durumsuz ECMP yönlendirme ve kuyruk gecikmesi)
│   │   └── reward_engine.py               # GreenRewardEngine (çok amaçlı ödül + opsiyonel carbon_multiplier)
│   ├── agents/
│   │   ├── checkpoint_bundle.py           # REV-05 SHA-256 atomik paketleme (save/verify/promote/rollback)
│   │   ├── rl_agent.py                    # GreenRLAgent (PPO/DQN, GreenDCNFeaturesExtractor, provenance)
│   │   ├── hybrid_dc_pipeline.py          # Sızıntısız hybrid_dc eğitim, val seçimi, unseen test & PolicyBridge
│   │   ├── safety.py                      # SafeAgent & gözlem tabanlı TelemetrySafetyFilter
│   │   ├── baselines.py                   # OSPFBaselineAgent, StaticHeuristicAgent, ThresholdLoadAgent
│   │   ├── live_trainer.py                # LiveTrainingManager ve LiveHeadToHeadArena (kilit korumalı)
│   │   ├── evaluate.py                    # Ortalama, standart sapma ve %95 güven aralığı yardımcıları
│   │   └── experiments.py                 # Çoklu senaryo deney yardımcıları
│   ├── sdn/
│   │   ├── policy_bridge.py               # Saf Python OpenFlow 1.3 plan üretici ve doğrulayıcı
│   │   ├── controller.py                  # Ryu / OpenFlow 1.3 uyumlu yeşil yönlendirme denetleyicisi
│   │   └── mininet_exporter.py            # Mininet topoloji betiği dışa aktarıcısı
│   └── web/
│       ├── server.py                      # SEC-02 FastAPI lifespan, kilit hiyerarşisi ve WebSocket hub'ı
│       └── static/                        # Canlı görselleştirme arayüzü (index.html, app.js, styles.css)
├── scripts/
│   ├── train.py                           # Genel CLI RL eğitim betiği
│   ├── train_pilot_fattree_k4.py          # Fat-Tree k=4 kontrollü pilot eğitim betiği
│   ├── run_rev08_experiments.py           # REV-08 çoklu-tohum eşleştirilmiş deney ve ablasyon çalıştırıcısı
│   ├── benchmark.py / benchmark_k6.py     # Fat-Tree k=4 ve k=6 benchmark betikleri
│   ├── generate_final_figures.py          # 300-DPI yayın figürleri üreticisi (results/figures/*.png)
│   ├── generate_objective_benchmark_pdf.py# 6 sayfalık Türkçe karşılaştırma PDF raporu üreticisi
│   └── ...                                # Teşhis, doğrulama ve tarihsel arşiv betikleri
├── mininet_scripts/                       # İsteğe bağlı Mininet/Ryu doğrulama betikleri (fattree_topo.py, ryu_green_controller.py)
├── models/                                # Doğrulanmış REV-05 PPO/DQN paketleri (.zip, .pkl, _metadata.json)
├── results/
│   ├── figures/                           # 300-DPI PNG yayın grafikleri
│   ├── objective_benchmark_stats.json     # Eşleştirilmiş istatistiksel testler ve k=4/k=6/NSFNET özetleri
│   ├── rev08_multiseed_summary.json       # 5 tohumlu (15 bölüm/politika) REV-08 istatistiksel çıktısı
│   ├── final_hybrid_dc_benchmark.json     # 240 adımlık unseen hybrid_dc stres testi çıktısı
│   ├── GreenNet_RL_Objektif_Karsilastirma_Raporu.pdf # 6 sayfalık Türkçe karşılaştırma raporu
│   └── EXPERIMENT_REPORT.md / ABLATION_REPORT.md     # Tarihsel deney ve ablasyon raporları
└── tests/                                 # 255 otomatik birim, entegrasyon, güvenlik ve regresyon testi
```

---

## 5. Mimari Genel Bakış

Ayrıntılı katman tasarımı, kilit hiyerarşisi ve bileşen sözleşmeleri için **[ARCHITECTURE.md](ARCHITECTURE.md)** dosyasına bakabilirsiniz.

```mermaid
flowchart TD
    subgraph Config ["Merkezi Yapılandırma"]
        CFG["config.json + src/config.py"]
    end

    subgraph DataEnv ["Veri ve Gymnasium / NetworkX Ortamı"]
        DATA["dc_traffic_loader.py (DCTCP/VL2/FB_CDF + Alibaba Trace)"]
        ENV["GreenNetworkEnv (src/env/green_network_env.py)"]
        RTE["FlowRoutingEngine (ECMP, Gecikme, Kayıp)"]
        PWR["NetworkPowerModel (140W/8W, 350J, IEEE 802.3az)"]
        RWD["GreenRewardEngine (Çok Amaçlı Ödül + Karbon Çarpanı)"]
        DATA --> ENV
        ENV --> RTE
        ENV --> PWR
        RTE --> RWD
        PWR --> RWD
    end

    subgraph Agents ["RL Ajanı, Güvenlik Kalkanı ve REV-05 Paketleri"]
        BND["checkpoint_bundle.py (save_sb3_bundle / verify_bundle SHA-256)"]
        RL["GreenRLAgent (PPO + VecNormalize / DQN + ReplayBuffer)"]
        SF["Nedensel SafeFilter (RL-05: t ve t-1 Telemetri)"]
        BND --> RL
        RL -->|"requested_action"| SF
        SF -->|"applied_action"| ENV
    end

    subgraph Interfaces ["SDN ve Web Katmanı"]
        PB["PolicyBridge (Saf Python OpenFlow 1.3 Planı)"]
        WEB["FastAPI + WebSocket Arena (src/web/server.py — SEC-02)"]
        BND --> PB
        BND --> WEB
        ENV --> WEB
    end

    CFG --> DataEnv
    CFG --> Agents
```

---

## 6. Yapılandırma ve Ortam Değişkenleri

### A. Ortam Değişkenleri (`.env` / `os.getenv`)
Kod tabanı (`run.py`, `src/`, `scripts/`) uygulama içi gizli anahtar veya özel bir `.env` dosyası **okumamaktadır** (`os.getenv` / `os.environ` çağrısı yoktur). Yalnızca `Dockerfile` ve `docker-compose.yml` içerisinde standart Python çalışma zamanı değişkenleri tanımlıdır:

| Ortam Değişkeni | Varsayılan (Docker) | Görevi |
|---|---|---|
| `PYTHONDONTWRITEBYTECODE` | `1` | `.pyc` bayt kodu dosyalarının yazılmasını engeller |
| `PYTHONUNBUFFERED` | `1` | Standart çıktı loglarının tamponlanmadan anında akmasını sağlar |

### B. Merkezi Yapılandırma Parametreleri (`config.json` $\rightarrow$ `src/config.py`)
Tüm fiziksel, çevresel, ödül, güvenlik ve ajan sabitleri kök dizindeki `config.json` dosyasından dosya değişiklik zamanına (`st_mtime_ns`) duyarlı olarak dinamik yüklenir:

| Bölüm | Parametre | Varsayılan Değer | Açıklama |
|---|---|---|---|
| **`power_model`** | `chassis_base_power_w` / `switch_sleep_power_w` | `140.0 W` / `8.0 W` | Aktif şasi taban gücü ve hızlı bekleme (Suspend-to-RAM) uyku gücü |
| **`power_model`** | `port_active_power_w` / `port_lpi_power_w` / `port_off_power_w` | `12.0 W` / `1.0 W` / `0.0 W` | Aktif, IEEE 802.3az LPI ve kapalı (admin-down) port güçleri |
| **`power_model`** | `wakeup_energy_penalty_j` / `port_wakeup_energy_j` | `350.0 J` / `2.0 J` | Şasi ve port uyanma geçiş enerji cezası |
| **`power_model`** | `wakeup_latency_s` / `wakeup_sync_delay_ms` / `wakeup_capacity_factor` | `2.5 s` / `0.45 ms` / `0.9` | Uyanma süresi, senkronizasyon ek gecikmesi ve geçici kapasite faktörü |
| **`power_model`** | `base_carbon_intensity_g_per_kwh` | `420.0 gCO₂/kWh` | Referans elektrik şebekesi karbon yoğunluğu |
| **`environment`** | `default_topology` / `default_k` / `default_link_capacity_mbps` | `"fattree_k4"` / `4` / `1000.0` | Varsayılan topoloji ve bağlantı kapasitesi |
| **`environment`** | `step_duration_s` / `max_steps_per_episode` | `720.0 s` / `150` | Simülasyon adım süresi (12 dk) ve bölüm uzunluğu |
| **`environment`** | `sla_delay_ms_fattree` / `sla_loss_rate` | `3.5 ms` / `0.01` (`%1.0`) | Resmi SLA gecikme ve paket kaybı eşikleri |
| **`environment`** | `congestion_threshold` / `min_dwell_steps` / `train_seed_limit` | `0.85` / `3` / `50000` | Darboğaz eşiği, minimum eylem bekleme süresi ve eğitim tohum sınırı |
| **`reward`** | `energy_weight` / `delay_weight` / `loss_weight` / `override_penalty_weight` | `2.5` / `1.0` / `5.0` / `0.0` | Ana ödül bileşeni ağırlıkları (`reward_scale = 1.0`) |
| **`reward`** | `carbon_aware_enabled` / `carbon_intensity_weight` / `carbon_intensity_reference_g_per_kwh` | `false` / `0.0` / `400.0` | İsteğe bağlı karbon duyarlı ödül çarpanı (varsayılan kapalı) |
| **`safety`** | `safe_util_limit` / `safety_headroom` / `balance_factor` | `0.85` / `1.25` / `1.3` | `SafeFilter` doluluk üst sınırı ve ECMP dengesizlik güvenlik marjı |
| **`splits`** | `train_ratio` / `val_ratio` / `embargo_steps` | `0.7` / `0.15` / `4` | Kronolojik veri bölmesi oranları ve sınırlar arası sızıntı tamponu |

---

## 7. Test ve Kalite Kontrolleri

Proje **255 otomatik test** ile doğrulanmaktadır ve `.github/workflows/ci.yml` üzerinde her `push` ve `pull_request` işleminde (`main`, `RL-2`, `RL_v3`) Ubuntu / Python 3.12 ortamında otomatik koşturulur.

```powershell
# Tam regresyon test paketi (255 passed, 0 failed, 0 skipped)
python -B -m pytest tests/ -q -p no:cacheprovider

# Alan bazlı hedefli doğrulama komutları
python -B -m pytest tests/test_checkpoint_bundle.py tests/test_rl_correctness.py -q -p no:cacheprovider
python -B -m pytest tests/test_dc_hybrid_traffic.py tests/test_hybrid_dc_step2.py -q -p no:cacheprovider
python -B -m pytest tests/test_rev06_safety_sla.py tests/test_carbon_aware.py -q -p no:cacheprovider
python -B -m pytest tests/test_sec02_concurrency.py tests/test_web_security.py tests/test_sdn_bridge.py -q -p no:cacheprovider
python -B -m pytest tests/test_rev08_reproducible_experiments.py -q -p no:cacheprovider

# Biçimlendirme / boşluk hijyeni kontrolü
git diff --check
```

* **Test Kapsamı:** `REV-05` SHA-256 paket bütünlüğü ve geri-alma (`test_checkpoint_bundle.py`), `RL` doğruluğu/RNG izolasyonu (`test_rl_correctness.py`, `test_telemetry_normalization.py`), `REV-06` nedensel güvenlik (`test_rev06_safety_sla.py`, `test_audit_fixes.py`), `REV-07` modülerlik ve `config.json` (`test_rev07_modular_clean_code.py`), `hybrid_dc` sızıntısızlık (`test_dc_hybrid_traffic.py`, `test_hybrid_dc_step2.py`), karbon duyarlı ödül (`test_carbon_aware.py`), `SEC-01`/`SEC-02` web güvenliği ve eşzamanlılık (`test_web_security.py`, `test_sec02_concurrency.py`) ile SDN köprüsü (`test_sdn_bridge.py`, `test_mininet_script.py`).
* **Linter / Tip Kontrolü Notu:** Depoda harici bir `ruff`/`flake8`/`mypy` yapılandırma dosyası bulunmamaktadır; kod tabanı standart PEP8, tip ipuçları ve `git diff --check` hijyen disiplini ile sürdürülmektedir.

---

## 8. Dağıtım ve Operasyonel Notlar

* **Web Sunucusu ve Eşzamanlılık (`SEC-02`):** `src/web/server.py`, tek süreçli yerel `uvicorn` sunucusu için tasarlanmıştır. İçe aktarma yan etkisi yoktur; bileşenler FastAPI `_lifespan` içinde başlatılır/kapatılır (`shutdown_server_state` arka plan iş parçacıklarını temiz sonlandırır). Paylaşılan durum mutasyonları kilitlenme (deadlock) önleyici kesin sırayla (`1. sim_engine._lock` $\rightarrow$ `2. _arena_lock`) korunur ve başarısız topoloji/model geçişlerinde atomik geri alma (rollback) uygulanır.
* **Docker Dağıtımı:** `docker compose up --build` komutu `python:3.12-slim` imajı üzerinde `python run.py --host 0.0.0.0 --port 8000` sürecini başlatır; `Dockerfile` her 30 saniyede bir `http://127.0.0.1:8000/` uç noktasını `urllib.request` ile denetleyen yerleşik `HEALTHCHECK` içerir.
* **Model Yükleme, `UNLOADED` ve Güvenlik Davranışı (`RL-02`, `RL-04`, `SEC-01`):**
  * `GreenRLAgent` varsayılan olarak `auto_load=False` ile başlar ve yalnızca güvenilir `models/` dizini içindeki (path-traversal korumalı) SHA-256 doğrulanmış REV-05 paketlerini yükler.
  * Doğrulanmış bir paket bulunamazsa veya şema/topoloji uyuşmazsa sistem **asla gizlice eğitimsiz model veya sezgisel yedek ikame etmez**; web telemetrisi açıkça `rl_policy_loaded: false`, `active_policy_type: "UNLOADED"` ve karşılaştırma tasarrufu için JSON `null` döner. Sezgisel yedek yalnızca açık opt-in (`allow_fallback=True`) ile etkinleşir.
* **CPU / Bellek Çalışma Notu:** Mevcut `[128, 128]` MLP mimarileri ve NetworkX tabanlı ortam adımları nedeniyle CPU yürütmesi küçük tensörlerde GPU transfer yükünden kurtulur (`PyTorch 2.15.0+cpu` ile `Fat-Tree k=4` 30K adım eğitimi ~163 s, `255` testlik tam regresyon ~195 s sürer).
* **İsteğe Bağlı Mininet / Ryu Entegrasyonu:** `mininet_scripts/` (`fattree_topo.py`, `ryu_green_controller.py`, `test_mininet_experiments.py`, `README_MININET.md`) Linux üzerinde isteğe bağlı Open vSwitch / Mininet / Ryu doğrulaması için dışa aktarılmış betikleri içerir; ana Python paketi ve test paketi Mininet kurulumu gerektirmez.

---

## 9. Araştırma Problemi ve Metodoloji

### A. Araştırma Problemi
Veri merkezi ağları pik trafik (flash-crowd) senaryoları için yüksek yedeklilikle boyutlandırılır; buna karşın tipik çalışma saatlerinde bağlantı kullanımı çoğunlukla `%15–%40` aralığındadır. Enerji-kör yönlendirme standartları (**OSPF/ECMP**) trafiği tüm omurga anahtarlarına yayarak boşta çalışma güç tüketimini (şasi başına `140 W` taban güç) sürekli yüksek tutar. Buna karşılık basit saat tabanlı (**Static Heuristic**) veya reaktif eşik tabanlı (**Threshold**) kapatma kuralları, ağır kuyruklu fil akışlarını ve topoloji darboğazlarını kavrayamadığı için paket kaybı ve SLA ihlallerini dramatik biçimde artırır.

### B. MDP Formülasyonu (`GreenNetworkEnv`)
* **Durum Uzayı ($S$):** Sürekli normalize öznitelik vektörü `Box(0.0, 5.0, shape=(N_core + N_link + 3,), dtype=float32)`:
  * Omurga anahtar durumları (`1.0`: aktif, `0.5`: uyanıyor/senkronize oluyor, `0.0`: `8 W` uyku),
  * Bağlantı doluluk oranları ($U_e \in [0, 2]$),
  * 3 nedensel bağlam özniteliği: eğim-duyarlı günlük yük faktörü, normalize toplam trafik talebi ve podlar arası akış yoğunluğu.
  * Topolojiye göre boyutlar: `fattree_k4` $\rightarrow$ **`55`**, `fattree_k6` $\rightarrow$ **`174`**, `nsfnet` $\rightarrow$ **`42`**.
* **Eylem Uzayı ($A$):** `Discrete(8)` ayrık çalışma modu. `switch_sleep` modunda aktif tutulacak omurga anahtarı alt kümelerini (`k=4` için `1` $\rightarrow$ `4` core; `k=6` için `1` $\rightarrow$ `9` core), `link_level` modunda uyutulacak yedekli bağlantı kümelerini belirler.
* **Çok Amaçlı Ödül Fonksiyonu ($R_t$ — `src/env/reward_engine.py`):**

$$
R_t = \left( m_{\text{carbon}} \cdot R_{\text{energy}} - m_{\text{carbon}} \cdot P_{\text{waste}} - P_{\text{delay}} - P_{\text{loss}} - P_{\text{congestion}} - P_{\text{switching}} - P_{\text{flapping}} - P_{\text{wakeup}} - P_{\text{port\_wakeup}} - P_{\text{override}} \right) \times \text{scale}
$$

Burada:
* $R_{\text{energy}} = \frac{N_{\text{core}} - N_{\text{active}}}{N_{\text{core}}} \cdot 16.0 \cdot \frac{w_e}{2.5}$,
* $P_{\text{waste}}$ yalnızca omurga (`core-agg`) doluluğu `< 0.70` iken fazla açık bırakılan çekirdekleri cezalandırır (`C9` düzeltmesi; alakasız kenar darboğazları omurga israf cezasını bastırmaz),
* $P_{\text{delay}}$ ortalama gecikmeyi ve $D_{\text{avg}} > \text{SLA}_{\text{delay}}$ (`3.5 ms`) aşımını cezalandırır,
* Opsiyonel karbon çarpanı (`carbon_aware_enabled=False` iken özdeş olarak $m_{\text{carbon}} = 1.0$):
  $$m_{\text{carbon}} = 1.0 + w_{\text{carbon}} \cdot \max\!\left(0.0,\; \frac{CI - CI_{\text{ref}}}{CI_{\text{ref}}}\right)$$

### C. Analitik Enerji ve Geçiş Maliyeti Modeli (`src/network/power_model.py`)
Üç karşılıklı dışlayıcı güç mekanizması analitik olarak modellenir:
1. **Şasi Uyku Modu:** Uyuyan anahtar $P_{\text{sleep}} = 8.0\text{ W}$ çeker, bağlı portları `OFF` ($0.0\text{ W}$) kabul edilir.
2. **Aktif Şasi ve Port Yönetimi:** Aktif anahtar taban gücü $P_{\text{chassis}} = 140.0\text{ W}$'tır. Bağlantı kapalıysa port $P_{\text{off}} = 0.0\text{ W}$; bağlantı açık fakat boşta ise ($u \le 0$) $P_{\text{LPI}} = 1.0\text{ W}$; trafik taşıyorsa IEEE 802.3az EEE enterpolasyonu uygulanır:
   $$P_{\text{port}}(u) = P_{\text{LPI}} + \left(P_{\text{active}} - P_{\text{LPI}}\right) \cdot \min\left(1.0,\; \max(0.0, u) + f_{\text{min}}\right), \quad f_{\text{min}} = 0.05$$
3. **Uyanma Enerjisi ve Gecikmesi:** Uyuyan her şasi uyandırıldığında $E_{\text{wake}} = 350.0\text{ J}$ (port için $2.0\text{ J}$), $2.5\text{ s}$ uyanma süresi ve geçiş adımında $+0.45\text{ ms}$ senkronizasyon gecikmesi (`wakeup_capacity_factor = 0.90`) uygulanır.

### D. Nedensel `SafeFilter` Varsayımları (`RL-05`)
* Karar anında yalnızca gözlenmiş geçmiş/mevcut talep matrisi (`t` ve `t-1`) kullanılır; gelecekteki `t+1` trafiğine bakılmaz.
* Aday eylem aktif alt-graf üzerinde yeniden yönlendirilerek (`FlowRoutingEngine`) `safety_headroom = 1.25` ölçeği altında tüm host çiftlerinin ulaşılabilirliği ve maks. hat doluluğunun `safe_util_limit = 0.85` altında kalması denetlenir; ihlal varsa en düşük güçlü güvenli üst eyleme yükseltilir (`action_overridden = True`).

---

## 10. Veri Setleri ve Ön İşleme

| Veri Katmanı | Kaynak / Profil | Kullanım Amacı ve Kapsamı | Erişim & Lisans Notu |
|---|---|---|---|
| **Ampirik Akış Boyutu CDF'leri** | `DCTCP_CDF` (Microsoft Web Search, `0–30 MB`), `VL2_CDF` (Microsoft Data Mining, `0–1 GB`), `FB_CDF` (Meta/Facebook Hadoop & Cache) | Ağır kuyruklu fare/fil akış boyutlarını ters dönüşüm örneklemesi (`inverse_cdf`) ile üretme (`src/data/dc_traffic_loader.py`) | Yayımlanmış akademik CDF tabloları kod içinde yerleşik (sıfır dış indirme); isteğe bağlı yerel `empirical-traffic-gen` dosyaları da desteklenir |
| **Küme Zaman Serisi İzleri** | Alibaba `cluster-trace-gpu-v2020` (`pai_jobs`: 2.207 adet 300s dilim), `cluster-trace-v2026-GenAI` (`genai_qps`, `lora_requests`) ve yerleşik `alibaba_envelope` | Günlük (diurnal) yük dalgalanması, çok adımlı burst pencereleri ve SHA-256 deterministik kiracı $\rightarrow$ sunucu ağırlık eşlemesi | Alibaba Cluster Trace Programı açık araştırma verileri; yerel dosya yokken yerleşik deterministik `alibaba_envelope` devreye girer |
| **Topoloji Verileri** | `Fat-Tree k=4` (20 sw / 16 host), `Fat-Tree k=6` (45 sw / 54 host), `NSFNET` (14 router / 21 omurga hattı) | Çok-yollu DCN konsolidasyon ve seyrek WAN genelleme testleri (`src/network/topology.py`) | Standart akademik topolojiler, `TopologyFactory` içinde yerleşik |

### Ön İşleme ve Sızıntısız (`Leakage-Free`) Bölme Protokolü
1. **Zaman Serisi Ölçekleme:** Ham küme olayları `300 s` dilimlere toplanır (`_aggregate_events_to_buckets`), ardından $\log(1 + x)$ dönüşümü ve $P_{10}$–$P_{50}$–$P_{95}$ dayanıklı persentil ölçeklemesi ile `[0.25, 2.20]` günlük yük çarpanlarına ve `P95` / $2\sigma$ burst bayraklarına dönüştürülür.
2. **Kronolojik Embargo Bölmesi (`config.json -> splits`):** `2.207` dilimlik Alibaba `pai_jobs` izi katı kronolojik sırayla ve sınırlar arasında **`embargo_steps = 4`** güvenlik tamponuyla ayrılır:
   $$\underbrace{1539}_{\text{Train (\%70)}} + \underbrace{4}_{\text{Embargo}} + \underbrace{329}_{\text{Val (\%15)}} + \underbrace{4}_{\text{Embargo}} + \underbrace{331}_{\text{Test (\%15, }[1876, 2207)\text{)}} = 2207 \text{ dilim}$$
3. **Kesişimsiz Tohum Havuzları (`SplitLeakageError` Korumalı):** **Train `[0, 50.000)`**, **Validation `[60.000, 70.000)`**, **Test `[70.000, 80.000)`**.
4. **Tarihsel Arşiv Notu:** Erken araştırma fazında (Bölüm 4–9) test edilen SNDlib Abilene WAN verisi, seyrek WAN router kapatmasının grafı parçaladığı kanıtlandığından aktif kod/test paketinden çıkarılmıştır (`BLOCKER-4` kapalı); yalnızca geçmiş JSON çıktıları arşiv amaçlı korunmaktadır.

---

## 11. Deneysel Kurulum ve Hiperparametreler

### A. Doğrulanmış Yazılım ve Donanım Ortamı
* **Çalışma Ortamı:** Python `3.12.10`, PyTorch `2.15.0+cpu` (`CUDA: False`), Gymnasium `1.4.0`, Stable-Baselines3 `2.9.2`, NetworkX `3.7`, NumPy `1.26.4`, SciPy `1.17.1`, FastAPI `0.165.0`.
* **Tohum Protokolü:** Eğitim tohumu `seed = 42` (`[0, 50.000)`), validasyon aday seçimi `[60.000, 70.000)`, final test değerlendirmeleri `70001..70005` (`[70.000, 80.000)`).

### B. Temel RL Hiperparametreleri (`config.json -> agents`)

| Parametre | PPO | DQN |
|---|---|---|
| `gamma` (İndirgeme Faktörü) | `0.98` | `0.98` |
| `learning_rate` | `3e-4` (`0.0003`) | `3e-4` (`0.0003`) |
| Ağ Mimarisi (`net_arch`) | `pi: [128, 128]`, `vf: [128, 128]` | `[128, 128]` |
| `batch_size` | `64` | `64` |
| Algoritmaya Özel Parametreler | `n_steps = 256`, `n_epochs = 10`, `gae_lambda = 0.95`, `clip_range = 0.2`, `ent_coef = 0.02`, `VecNormalize(norm_reward=True)` | `buffer_size = 10000`, `learning_starts = 500`, `train_freq = 4`, `target_update_interval = 250`, `exploration_fraction = 0.2` (`1.0 -> 0.05`) |

### C. Yükseltilmiş REV-05 SHA-256 Model Paketleri (`models/`)

| Paket (`models/`) | Topoloji | Algoritma (`policy_origin`) | Gözlem / Eylem | Eğitim / Val-Seçim Adımı | Doğrulanmış `bundle_id` | Yan Dosyalar |
|---|---|---|---:|---:|---|---|
| `ppo_green_agent_fattree_k4.zip` | `fattree_k4` | `PPO` (`pure_ppo`) | `(55,)` / `8` | `30.208` / `15.000` | `0ea83a13270644479f2bb20d0240d294` | `_vecnormalize.pkl`, `_metadata.json` |
| `ppo_green_agent.zip` *(Varsayılan Arena)* | `fattree_k4` | `PPO` (`pure_ppo`) | `(55,)` / `8` | `30.208` / `15.000` | `20d21edcb8e842ad9156a92dbbb7f0bd` | `_vecnormalize.pkl`, `_metadata.json` |
| `dqn_green_agent_fattree_k4.zip` | `fattree_k4` | `DQN` (`pure_dqn`) | `(55,)` / `8` | `20.000` / `5.000` | `dbb227e23d3841af8705755ad54d6619` | `_replay_buffer.pkl`, `_metadata.json` |
| `ppo_green_agent_fattree_k6.zip` | `fattree_k6` | `PPO` (`pure_ppo`) | `(174,)` / `8` | `20.224` / `5.000` | `7ad0baf8b3e04f45bb60fc5df1929db8` | `_vecnormalize.pkl`, `_metadata.json` |
| `ppo_green_agent_nsfnet.zip` | `nsfnet` | `PPO` (`pure_ppo`) | `(42,)` / `8` | `20.224` / `5.000` | `59d3447cca2740b3af47ab496937fbc0` | `_vecnormalize.pkl`, `_metadata.json` |

---

## 12. Sonuçlar, İstatistiksel Karşılaştırmalar ve Sınırlılıklar

Aşağıdaki tüm sayılar doğrudan **`results/objective_benchmark_stats.json`**, **`results/rev08_multiseed_summary.json`** ve **`results/final_hybrid_dc_benchmark.json`** dosyalarından alınmıştır.

### A. Fat-Tree `k=4` Çoklu-Tohum Karşılaştırması (5 İzole Tohum `70001–70005` $\times$ 3 Senaryo = 15 Bölüm/Politika)

| Politika | Toplam Enerji (kWh) | Tasarruf vs. OSPF (%) | Ort. Gecikme (ms) | P95 Gecikme (ms) | Paket Kaybı (%) | SLA İhlali (%) | Switch Toggles | QoS-Güvenli ($\le +1$ pp) | Bileşik Skor |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| **OSPF / ECMP** | `36.217 ± 1.016` | `0.00 ± 0.00%` | `2.896` | `14.986` | `5.54%` | `5.56%` | `0.0` | Evet | `0.00` |
| **Static Heuristic** | `33.391 ± 0.980` | `7.81 ± 0.27%` | `3.218` | `15.974` | `6.22%` | `6.67%` | `13.6` | Hayır | `+1.61` |
| **Threshold** | `31.495 ± 1.488` | `13.08 ± 1.68%` | `3.851` | `21.093` | `8.04%` | `10.89%` | `12.5` | Hayır | `-13.07` |
| **PPO (Raw)** | `32.944 ± 2.139` | `9.12 ± 3.56%` | `3.617` | `18.915` | `6.84%` | `10.11%` | `97.3` | Hayır | `-10.76` |
| **PPO + SafeFilter** | `33.355 ± 2.477` | **`8.01 ± 4.34%`** | `3.336` | `17.963` | `6.33%` | **`6.11%`** | `80.9` | **Evet** | **`+2.34`** |
| **DQN (Raw)** | `33.543 ± 1.884` | `7.45 ± 2.64%` | `3.143` | `17.033` | `6.09%` | `5.56%` | `13.7` | **Evet** | **`+5.10`** |
| **DQN + SafeFilter** | `33.626 ± 1.895` | **`7.22 ± 2.66%`** | `3.139` | `17.030` | `6.09%` | **`5.44%`** | **`13.8`** | **Evet** | **`+4.87`** |

*Objektif Bileşik Skor:* $\text{Skor} = \text{Tasarruf}(\%) - 3.0 \cdot \max(0, \Delta\text{SLA}) - 4.0 \cdot \max(0, \Delta\text{Loss}) - 0.01 \cdot \text{Toggles}$.

### B. Eşleştirilmiş İstatistiksel Hipotez Testleri (`Fat-Tree k=4`, $n = 15$)

| İkili Karşılaştırma ($A$ vs. $B$) | Fark ($A - B$) | Cohen's $d$ | Eşleştirilmiş *t*-testi $p$ | Wilcoxon $p$ | Yorum |
|---|---:|---:|---:|---:|---|
| **PPO + SafeFilter vs. OSPF** (Enerji Tasarrufu %) | `+8.01` | `+1.848` | `4.89e-06` (`< 0.0001`) | `6.10e-05` | Çok büyük ve anlamlı enerji kazancı |
| **DQN + SafeFilter vs. OSPF** (Enerji Tasarrufu %) | `+7.22` | `+2.712` | `5.06e-08` (`< 0.0001`) | `6.10e-05` | Çok büyük ve anlamlı enerji kazancı |
| **DQN + SafeFilter vs. Threshold** (SLA İhlali %) | `-5.44` | `-0.757` | `0.0110` | `0.0039` | Anlamlı biçimde daha az SLA ihlali |
| **PPO + SafeFilter vs. Threshold** (SLA İhlali %) | `-4.78` | `-0.720` | `0.0145` | `0.0078` | Anlamlı biçimde daha az SLA ihlali |
| **DQN + SafeFilter vs. Threshold** (Paket Kaybı %) | `-1.95` | `-0.992` | `0.0018` | `0.0020` | Büyük etkiyle daha düşük paket kaybı |
| **DQN + SafeFilter vs. Static Heuristic** (SLA İhlali %) | `-1.22` | `-0.763` | `0.0104` | `0.0156` | Anlamlı biçimde daha yüksek güvenlik |
| **PPO + SafeFilter vs. PPO (Raw)** (SLA İhlali %) | `-4.00` | `-0.663` | `0.0224` | `0.0625` | `SafeFilter` kalkanının doğrudan katkısı |

### C. Ağır Kuyruklu `hybrid_dc` Unseen Test Stres Sonuçları (`DCTCP`/`VL2` + Alibaba `pai_jobs`, 240 Adım)

| Politika | Ort. Güç (W) | Toplam Enerji (kWh) | Tasarruf (%) | Ort. Gecikme (ms) | P95 Gecikme (ms) | Paket Kaybı (%) | SLA İhlali (%) | Toggles | SafeFilter Override (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **OSPF** | `3191.69` | `153.2008` | `0.00%` | `14.238` | `31.097` | `22.47%` | `50.41%` | `0` | `0.00%` |
| **Static Heuristic** | `2989.10` | `143.4903` | `6.38%` | `15.342` | `35.850` | `24.49%` | `54.17%` | `284` | `0.00%` |
| **Threshold** | `2947.04` | `141.4623` | `7.96%` | `15.038` | `35.563` | `24.57%` | `56.25%` | `94` | `0.00%` |
| **PPO (Raw)** | `2989.90` | `143.5360` | `6.40%` | `15.137` | `35.342` | `23.80%` | `53.33%` | `430` | `0.00%` |
| **PPO + SafeFilter** | `3118.77` | `149.7089` | **`2.38%`** | **`14.367`** | **`32.072`** | **`22.66%`** | **`51.25%`** | `164` | `71.25%` |
| **DQN (Raw)** | `3082.51` | `147.9652` | `3.57%` | `14.455` | `32.748` | `22.76%` | `53.33%` | `96` | `0.00%` |
| **DQN + SafeFilter** | `3122.39` | `149.8798` | **`2.27%`** | **`14.361`** | **`32.130`** | **`22.65%`** | **`51.25%`** | `102` | **`15.83%`** |

*Düşük yük (`Low_WebSearch`, Seed `70001`):* `PPO + SafeFilter` **`%5.06`**, `DQN + SafeFilter` **`%5.00`** güvenli tasarruf sağlar. *Ani patlama (`Burst_HybridDC`, `2.10x`):* Her iki kalkanlı RL politikası tüm omurgaları açarak OSPF ile birebir aynı kayıp (`%64.8148`) ve gecikme (`43.078 ms`) değerini yakalar (**sıfır ek paket kaybı**).

### D. Çoklu Topoloji Genelleme Testi (`NSFNET` ve `Fat-Tree k=6`, $n = 9$ Bölüm)

| Topoloji | Politika | Tasarruf (%) | Ort. Gecikme (ms) | Paket Kaybı (%) | SLA İhlali (%) | Değerlendirme |
|---|---|---:|---:|---:|---:|---|
| **`NSFNET` (14 Router)** | OSPF / ECMP | `0.00%` | `14.293` | `3.77%` | `2.22%` | Referans |
| | Static Heuristic | `18.66%` | `16.706` | `37.34%` | `95.56%` | **Ağ Çöktü** (topoloji koptu) |
| | Threshold | `20.01%` | `17.103` | `40.19%` | `97.78%` | **Ağ Çöktü** (topoloji koptu) |
| | **PPO + SafeFilter** | `0.00%` | **`14.293`** | **`3.77%`** | **`2.22%`** | **Güvenli** (WAN kısıtını öğrendi) |
| **`Fat-Tree k=6` (54 Host)** | OSPF / ECMP | `0.00%` | `0.633` | `0.00%` | `0.00%` | Referans |
| | Static Heuristic / Threshold | `13.81%` / `14.24%` | `0.671` / `0.663` | `0.00%` | `0.00%` | Bol kapasitede yüksek tasarruf |
| | **PPO + SafeFilter** *(20K pilot)* | `2.06%` | **`0.633`** | **`0.00%`** | **`0.00%`** | Güvenli (kısa CPU pilot bütçesi) |

### E. Yayın Kalitesinde Figürler (`results/figures/`)

![Enerji-Gecikme-SLA Pareto Ödünleşimi](results/figures/energy_delay_pareto.png)
![Trafik Rejimlerine Göre Enerji Tasarrufu](results/figures/regime_savings_comparison.png)
![SafeFilter QoS Koruması ve Müdahale Oranı](results/figures/safefilter_override_sla_tradeoff.png)

### F. Akademik Sınırlılıklar ve Objektif Tartışma
1. **Topolojiler Arası Genelleme (`Fat-Tree k=6` ve `NSFNET`):**
   * `Fat-Tree k=6` topolojisi `174` boyutlu bir gözlem uzayına sahiptir; mevcut yerel CPU pilotu (`20.224` adım) sıfır kayıp ve en düşük gecikme (`0.633 ms`) ile muhafazakâr biçimde `%2.06` tasarrufa yakınsamış, düşük yüklü sentetik senaryolarda statik kuralların (`%13.8–%14.2`) gerisinde kalmıştır. `k=6`'nın teorik `%17.5` (`1.170 W`) çekirdek uyku potansiyeline ulaşmak için `100K+` adımlık uzun eğitim gereklidir.
   * `NSFNET` gibi seyrek WAN omurgalarında yönlendirici şasisi kapatmak düğümleri kopardığından (`Static`/`Threshold` `%95.6–%97.8` SLA ihlali verir), `switch_sleep` modunda RL'in `%0` tasarrufla tam erişilebilirliği koruması topolojik olarak zorunludur; WAN'da anlamlı tasarruf yalnızca bağlantı/EEE katmanında (`green_mode="link_level"`) mümkündür.
2. **Aşırı Tıkanıklık ve Fiziksel Kenar Portu Doyumu:** `hybrid_dc` stres testinde `Burst_HybridDC` (`2.10x`) sırasında 1 Gbps erişim/host bağlantıları fiziksel olarak dolduğu için OSPF dahi `%64.81` kayıp ve `%100` SLA ihlali üretmektedir. Bu nedenle tüm politikalar mutlak kayıp yerine OSPF'e göre **ek kayıp ($\Delta\text{Loss}$)** ve **ek SLA ($\Delta\text{SLA}$)** ölçütleriyle kıyaslanmıştır.
3. **Analitik Güç Varsayımı:** Güç (`W`), enerji (`kWh`) ve karbon (`kg CO₂`) çıktıları IEEE 802.3az literatür katsayılarına dayalı simülasyon çıktılarıdır; fiziksel anahtar donanımında wattmetre ölçümü yapılmamıştır.

---

## 13. Tekrarlanabilirlik (Reproducibility)

Depodaki tüm testleri, deney özetlerini, 300-DPI figürleri ve 6 sayfalık PDF raporunu sıfırdan doğrulamak için aşağıdaki sırayı izleyin:

```powershell
# Adım 1: Ortam ve kod bütünlüğünü 255 otomatik testle doğrula
python -B -m pytest tests/ -q -p no:cacheprovider

# Adım 2: REV-08 tohum izolasyonunu ve eşleştirilmiş değerlendirme hattını doğrula
python -B scripts/run_rev08_experiments.py
python -B scripts/run_rev08_experiments.py --smoke

# Adım 3: Sızıntısız hybrid_dc eğitim + SHA-256 bundle + PolicyBridge smoke hattını doğrula
python -B -c "from src.agents.hybrid_dc_pipeline import run_hybrid_dc_smoke; print(run_hybrid_dc_smoke())"

# Adım 4: 300-DPI benchmark figürlerini (results/figures/*.png) yeniden üret
python -B scripts/generate_final_figures.py --input results/final_hybrid_dc_benchmark.json --out-dir results/figures

# Adım 5: 6 sayfalık Türkçe karşılaştırma PDF raporunu yeniden üret
python -B scripts/generate_objective_benchmark_pdf.py --stats results/objective_benchmark_stats.json --out results/GreenNet_RL_Objektif_Karsilastirma_Raporu.pdf
```

---

## 14. Atıf (Citation) ve Akademik Kaynakça

Bu yazılımı, deney protokolünü veya bulgularını akademik çalışmalarınızda kullanırsanız aşağıdaki BibTeX kaydıyla atıf yapabilirsiniz:

```bibtex
@software{greennet_rl_2026,
  author       = {GreenNet-RL Contributors},
  title        = {{GreenNet-RL: Energy- and Carbon-Aware Data Center Network Optimization via Safe Reinforcement Learning}},
  year         = {2026},
  version      = {RL\_v3},
  url          = {https://github.com/ozkn-sefa/GreenNet-RL}
}
```

### Birincil Veri ve Yöntem Kaynakçası
1. M. Alizadeh et al., *"Data Center TCP (DCTCP),"* Proc. ACM SIGCOMM, pp. 63–74, 2010. (`DCTCP_CDF`)
2. A. Greenberg et al., *"VL2: A Scalable and Flexible Data Center Network,"* Proc. ACM SIGCOMM, pp. 51–62, 2009. (`VL2_CDF`)
3. A. Roy et al., *"Inside the Social Network's (Datacenter) Network,"* Proc. ACM SIGCOMM, pp. 123–137, 2015. (`FB_CDF`)
4. W. Bai et al., *"Information-Agnostic Flow Scheduling for Commodity Data Centers,"* Proc. USENIX NSDI, pp. 455–468, 2015. (`empirical-traffic-gen`)
5. Q. Weng et al., *"MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters,"* Proc. USENIX NSDI, pp. 945–960, 2022. (`alibaba/clusterdata`)
6. M. Al-Fares, A. Loukissas, and A. Vahdat, *"A Scalable, Commodity Data Center Network Architecture,"* Proc. ACM SIGCOMM, pp. 63–74, 2008. (`Fat-Tree`)
7. IEEE Std 802.3az-2010, *"Energy-Efficient Ethernet (EEE) Physical Layer Specifications,"* Oct. 2010.
8. K. Claffy, G. C. Polyzos, and H.-W. Braun, *"Traffic Characteristics of the T1 NSFNET Backbone,"* Proc. IEEE INFOCOM, pp. 885–892, 1993.

---

## 15. İlgili Raporlar ve Teknik Günlükler

* **[ARCHITECTURE.md](ARCHITECTURE.md):** Katmanlı yazılım mimarisi, `FlowRoutingEngine` / `GreenRewardEngine` ayrımı, `PolicyBridge` ve `SEC-02` sunucu yaşam döngüsü.
* **[REVISION_LOG.md](REVISION_LOG.md):** Projenin tüm revizyon geçmişi (`REV-01`–`REV-08`, Paket B1/B2 ve kök neden analizleri).
* **[results/GreenNet_RL_Objektif_Karsilastirma_Raporu.pdf](results/GreenNet_RL_Objektif_Karsilastirma_Raporu.pdf):** Herkes için sadeleştirilmiş 6 sayfalık Türkçe karşılaştırma ve doğrulama PDF raporu.
* **[results/EXPERIMENT_REPORT.md](results/EXPERIMENT_REPORT.md)** ve **[results/ABLATION_REPORT.md](results/ABLATION_REPORT.md):** Önceki deney ve ablasyon analizleri.

---

## 16. Lisans, Katkı ve İletişim

* **Lisans Durumu:** Bu depo akademik araştırma ve eğitim amaçlı bir açık kaynak prototipidir. Depo kök dizininde şu an bağımsız bir `LICENSE` dosyası bulunmamaktadır; halka açık dağıtım öncesinde proje sahiplerince resmi bir lisans dosyasının (ör. MIT veya Apache-2.0) eklenmesi önerilir.
* **Katkı Kuralları:** Yeni özellik veya düzeltme göndermeden önce tam test paketinin (`python -B -m pytest tests/ -q -p no:cacheprovider` — 255 test) eksiksiz geçmesi, tüm hiperparametrelerin `config.json` üzerinden yönetilmesi ve yeni modellerin `save_sb3_bundle` / `verify_bundle` SHA-256 sözleşmesine uyması beklenir.
* **Depo ve İletişim:** Sorular, hata bildirimleri ve akademik iş birliği için GitHub deposunun **Issues / Discussions** bölümünü kullanabilirsiniz: [https://github.com/ozkn-sefa/GreenNet-RL](https://github.com/ozkn-sefa/GreenNet-RL)
