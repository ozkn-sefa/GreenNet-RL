# GreenNet-RL 🌿

**Pekiştirmeli Öğrenme ile Enerji Verimli Ağ Trafiği Optimizasyonu**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.x-green.svg)](https://gymnasium.farama.org/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9.2-blueviolet.svg)](https://stable-baselines3.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Hybrid DC Pytest](https://img.shields.io/badge/Hybrid%20DC%20%26%20RL%20Pytest-41%20passed-brightgreen.svg)]()

---

## İçindekiler
1. [Proje Hakkında](#1-proje-hakkında)
2. [Sistem Mimarisi ve Matematiksel Model](#2-sistem-mimarisi-ve-matematiksel-model)
3. [Ağ Topolojileri](#3-ağ-topolojileri)
4. [Kurulum ve Doğrulama](#4-kurulum-ve-doğrulama)
5. [Çalıştırma, Eğitim ve Analiz Komutları](#5-çalıştırma-eğitim-ve-analiz-komutları)
6. [Deneysel Bulgular: PPO v1 vs. PPO v2 Karşılaştırması](#6-deneysel-bulgular-ppo-v1-vs-ppo-v2-karşılaştırması)
7. [Kontrollü QoS Kök Neden ve İyileştirme Deneyleri (Pilot v3 Temeli)](#7-kontrollü-qos-kök-neden-ve-iyileştirme-deneyleri-pilot-v3-temeli)
8. [Hibrit Veri Merkezi Trafiği (`hybrid_dc`), Doğrulanmış Bundle ve Görülmemiş Test Split Bulguları](#8-hibrit-veri-merkezi-trafiği-hybrid_dc-doğrulanmış-bundle-ve-görülmemiş-test-split-bulguları)
9. [Akademik Sınırlar ve Bilinen Kısıtlar](#9-akademik-sınırlar-ve-bilinen-kısıtlar)
10. [Teknik Revizyon Günlüğü](#10-teknik-revizyon-günlüğü)
11. [Proje Dizin Yapısı](#11-proje-dizin-yapısı)
12. [Geliştirme Yol Haritası](#12-geliştirme-yol-haritası)

---

## 1. Proje Hakkında

**GreenNet-RL**, veri merkezi ağlarında (Data Center Networks - DCN) ve geniş alan ağlarında (WAN) dinamik trafik dalgalanmalarına uyum sağlayarak ağ omurgasındaki gereksiz anahtarları ve bağlantıları derin uyku (chassis deep-sleep) veya düşük güç durumuna (IEEE 802.3az EEE/LPI) geçiren, bunu yaparken Hizmet Kalitesi (QoS - Quality of Service) gereksinimlerini (gecikme, paket kaybı, SLA ihlali) koruyan bir **Pekiştirmeli Öğrenme (Reinforcement Learning - RL)** araştırma ve simülasyon çerçevesidir.

Klasik yönlendirme mekanizmaları (OSPF/ECMP), ağ trafiği dip noktadayken dahi tüm omurga anahtarlarını tam kapasitede çalıştırarak ciddi bir enerji israfına yol açar. GreenNet-RL; **NetworkX** graf mimarisi, **Gymnasium** uyumlu MDP simülasyonu, **Stable-Baselines3 (PPO ve DQN)** ajanları, **SafeFilter** güvenlik kalkanı, ampirik veri merkezi akış/küme izi hattı (`hybrid_dc`), SHA-256 doğrulamalı çoklu dosya checkpoint paketleri (`save_sb3_bundle`) ve saf Python SDN karar köprüsünü (`PolicyBridge`) bir araya getirerek enerji–QoS ödünleşimini (trade-off) sızıntısız bir deney protokolüyle çözer.

---

## 2. Sistem Mimarisi ve Matematiksel Model

### A. Mimari Akış Diyagramı

```mermaid
flowchart TD
    subgraph ControlLoop ["Adım Döngüsü (Step Loop)"]
        Agent["PPO Politikası (MlpPolicy)"] -->|"Ham Eylem (a_raw)"| Filter{"SafeFilter Kontrolü"}
        Telemetry["Geçmiş Telemetri (t-1)"] --> Filter
        Filter -->|"Güvenli ise"| AppliedAction["Uygulanan Eylem (a_t)"]
        Filter -->|"Riskli ise (Override)"| SafeUpgrade["Güvenli Eyleme Yükseltme"]
        SafeUpgrade --> AppliedAction

        AppliedAction --> Topology["NetworkX Ağ Topolojisi"]
        TrafficGen["Trafik Üretici (Adım t Trafiği)"] --> Routing["ECMP En Kısa Yol Yönlendirme"]
        Topology --> Routing

        Routing --> QoS["QoS Analizi (Gecikme, Kayıp, Darboğaz)"]
        AppliedAction --> PowerModel["Güç ve Enerji Modeli (IEEE 802.3az + Uyku)"]

        QoS --> RewardEngine["Çok Amaçlı Ödül Motoru"]
        PowerModel --> RewardEngine

        RewardEngine -->|"r_t (Normalize)"| RolloutBuffer["SB3 Rollout Buffer"]
        QoS --> NextObs["Yeni Gözlem (s_t+1)"]
        NextObs --> Agent
    end
```

### B. Çok Amaçlı Ödül Fonksiyonu

Ajanın optimizasyon hedefi, enerji tasarrufunu maksimize ederken QoS cezalarını minimize etmektir:

$$
R_t = \left( R_{\text{energy}} - P_{\text{waste}} - P_{\text{delay}} - P_{\text{loss}} - P_{\text{congestion}} - P_{\text{switching}} - P_{\text{flapping}} - P_{\text{wakeup}} - P_{\text{port\_wakeup}} - P_{\text{override}} \right) \times \text{scale}
$$

#### 1. Enerji Tasarrufu Ödülü ($R_{\text{energy}}$)

$$
R_{\text{energy}} = \frac{N_{\text{total\_cores}} - N_{\text{active\_cores}}}{N_{\text{total\_cores}}} \times 16.0 \times \frac{w_e}{2.5}
$$

Fat-Tree k=4 için:
- 1 Core aktifken: $R_{\text{energy}} = 12.0$ (%75 tasarruf)
- 2 Core aktifken: $R_{\text{energy}} = 8.0$ (%50 tasarruf)
- 4 Core aktifken: $R_{\text{energy}} = 0.0$ (%0 tasarruf)

#### 2. Aşırı Tahsisat / İsraf Cezası ($P_{\text{waste}}$)

Talep düşükken gereksiz omurga anahtarlarının açık tutulmasını cezalandırır ($N_{\text{active}} > N_{\text{safe}}$ ve $\text{MaxUtil} < 0.70$ olduğunda):

$$
P_{\text{waste}} = (N_{\text{active}} - N_{\text{safe}}) \times 3.5 \times w_{\text{waste}}
$$

#### 3. Gecikme Cezası ($P_{\text{delay}}$)

Trafik ağırlıklı uçtan uca ortalama gecikme ve SLA eşik aşımı cezası:

$$
P_{\text{delay}} = \frac{D_{\text{avg}}}{2.5} \times w_d + \max\left(0, D_{\text{avg}} - \text{SLA}_{\text{delay}}\right) \times 6.0 \times w_d
$$

#### 4. Paket Kaybı Cezası ($P_{\text{loss}}$)

$$
P_{\text{loss}} = (\text{Loss}_{\text{rate}} \times 50.0) \times w_{\text{loss}} \times \text{cfg}_{\text{loss}}
$$

#### 5. Geçiş ve Kararsızlık Cezaları ($P_{\text{switching}}, P_{\text{flapping}}, P_{\text{wakeup}}, P_{\text{port\_wakeup}}$)

Anahtarların sürekli açılıp kapanmasını, minimum bekleme süresini (dwell time < 3 adım), anahtar ve port link training uyanma enerji maliyetlerini sınırlar.

#### 6. Güvenlik Filtresi Müdahale Cezası ($P_{\text{override}}$)

Ajanın güvenli olmayan ham eylemler seçip SafeFilter'a tembelce yaslanmasını cezalandırmak üzere yapılandırılabilir bileşen (varsayılan: 0.0).

### C. SafeFilter Güvenlik Mekanizması

SafeFilter, ajanın önerdiği eylemin ($a_{\text{raw}}$) ağda tıkanıklık veya SLA ihlali yaratıp yaratmayacağını geçmiş telemetri ($t-1$) ve güvenlik marjı ($h$) üzerinden denetler:
- Eylem güvenliyse doğrudan uygulanır.
- Eylem güvensizse (tahmini doluluk > %85 veya tahmini gecikme > SLA), sistem eylemi en az güç tüketen güvenli üst eyleme (örneğin 1 core $\rightarrow$ 4 core) yükseltir.

---

## 3. Ağ Topolojileri

| Topoloji | Düğüm Sayısı | Anahtar Dağılımı | Bağlantı Sayısı | Bant Genişliği | Durum |
|---|---|---|---|---|---|
| **Fat-Tree k=4** | 20 Switch, 16 Host | 4 Core, 8 Aggregation, 8 Edge | 48 Link (32 omurga/pod + 16 host) | 1.0 Gbps / link (16 Gbps omurga bisection) | **PPO v1/v2 Pilotları + `hybrid_dc` PPO (30K) & DQN (20K) Unseen Test Benchmark Tamamlandı** |
| **Fat-Tree k=6** | 45 Switch, 54 Host | 9 Core, 18 Aggregation, 18 Edge | 162 Link | 1.0 Gbps / link | **Altyapı & Hibrit Yerellik Hazır (Henüz Uzun RL Eğitimi Yapılmadı)** |
| **SNDlib Abilene** | 12 Router (PoP) | WAN Omurga Grafı | 30 Yönlü Link (15 Çift) | 2.5 Gbps / link | **Pilot Eğitildi** (48.096 gerçek talep matrisi) |
| **NSFNET** | 14 Router (PoP) | WAN Omurga Grafı | 42 Yönlü Link (21 Çift) | 2.5 Gbps / link | **Topoloji & Trafik Uyumlu** |

> [!IMPORTANT]
> **Fat-Tree k=6 Durumu**: k=6 topolojisi kod mimarisinde, eylem haritalamasında ve test paketinde tam desteklenmektedir; ancak donanım ve süre sınırları gereği **k=6 üzerinde henüz uzun PPO eğitimi başlatılmamıştır**.

---

## 4. Kurulum ve Doğrulama

**Gereksinimler:** Python **3.12** önerilir (`numpy<2.0.0` uyumluluğu için).

```powershell
# 1. Depoyu klonlayın ve kök dizine geçin
git clone https://github.com/ozkn-sefa/GreenNet-RL.git
cd GreenNet-RL

# 2. Sanal ortamı oluşturun ve etkinleştirin (Windows PowerShell)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Bağımlılıkları kurun
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pytest

# 4. Hedefli RL, bundle ve hibrit trafik test paketini çalıştırın
python -B -m pytest tests/test_dc_hybrid_traffic.py tests/test_hybrid_dc_step2.py tests/test_checkpoint_bundle.py tests/test_rl_correctness.py -q -p no:cacheprovider
```

**Mevcut Test Durumu (`RL-2`):**
- Hibrit DCN trafik/split izolasyonu, Adım 2 PPO+DQN eğitim/benchmark/PolicyBridge, SHA-256 bundle doğrulaması ve RL doğruluk paketi (**41 passed**, 0 failed).
- Tam depoda `REV-05` sonrası 250+ test geçmektedir; önceden mevcut `BLOCKER-3` (2 SafeFilter telemetri/zamanlama testi) ve yerel ham SNDlib Abilene dosyasına bağımlı `BLOCKER-4` (8 `test_abilene_loader.py` testi) şeffaf biçimde korunmaktadır.

---

## 5. Çalıştırma, Eğitim ve Analiz Komutları

Aşağıdaki komutların tamamı geçerli proje dosyalarına dayanmakta olup doğrulanmıştır:

### A. İnteraktif Simülatör ve Web Paneli
FastAPI ve WebSockets tabanlı yerel izleme arayüzü:
```powershell
python run.py --host 127.0.0.1 --port 8000
```
Tarayıcıda `http://127.0.0.1:8000` adresinden canlı simülasyon adımlarını ve telemetriyi izleyebilirsiniz.

### B. Fat-Tree k=4 Pilot Eğitimi (Kontrollü Smoke Test)
Eğitim betiğinin doğrulanması için 2048 adımlık hızlı test:
```powershell
python scripts/train_pilot_fattree_k4.py --smoke-test
```
*(Tam 100K pilot eğitimi `--timesteps 100000` ile yürütülür; yeni tam eğitim başlatmadan önce onay alınmalıdır).*

### C. Teşhis ve Adım Adım İnceleme (Diagnose QoS)
PPO, OSPF ve Heuristic ajanların adım bazında darboğaz ve telemetri gecikmesini incelemek için:
```powershell
python scripts/diagnose_k4_qos.py
```

### D. Kontrollü SafeFilter ve Dinamik Headroom Deneyi
Birebir aynı başlangıç ve RNG koşullarında SafeFilter açık/kapalı ve dinamik headroom karşılaştırması:
```powershell
python scripts/controlled_safefilter_experiment.py
```

### E. Checkpoint Veri Doğrulama
Mevcut model checkpoint kayıtlarını ham JSON sonuçlarıyla doğrulamak için:
```powershell
python scripts/verify_checkpoint_tables.py
```

### F. Hibrit DCN Eğitimi (PPO & DQN) ve Görülmemiş `test` Split Kıyaslaması
Ampirik akış dağılımları (`DCTCP_CDF`, `VL2_CDF`, `FB_CDF`) ve Alibaba `clusterdata` zaman serileri üzerinde sızıntısız `train`/`val`/`test` bölmesiyle sıfırdan PPO ve DQN eğitmek, SHA-256 doğrulamalı bundle yayınlamak (`save_sb3_bundle`), saf Python `PolicyBridge` uyumluluğunu doğrulamak ve görülmemiş `test` split üzerinde 5 politikayı kıyaslamak için:
```powershell
python -B scripts/train_and_benchmark_hybrid_dc.py `
  --algos PPO DQN `
  --ppo-timesteps 30000 `
  --dqn-timesteps 20000 `
  --eval-freq 5000 `
  --output-dir artifacts/hybrid_dc_step2
```

---

## 6. Deneysel Bulgular: PPO v1 vs. PPO v2 Karşılaştırması

Fat-Tree k=4 üzerinde icra edilen ilk 100K pilot (v1: normalizasyonsuz) ile ikinci kontrollü 100K pilot (v2: `VecNormalize(norm_reward=True, clip_reward=inf)` + `Monitor`) arasındaki doğrulanmış sonuçlar:

### A. Değer Fonksiyonu ve Öğrenme Kararlılığı
| Metrik | Pilot 1 (v1: VecNormalize Yok) | Pilot 2 (v2: VecNormalize + Monitor) | Açıklama |
|---|---|---|---|
| **Value Loss** | **$1.07 \times 10^8$ ($107,000,000$)** | **0.001 – 0.05 (Ort. ~0.01)** | Sayısal patlama önlendi, kritik ağı normalize varyansla stabilize edildi |
| **`ep_rew_mean` Telemetrisi** | 0.0 (Kayıt açığı) | **-65K .. -239K (Gerçek getiriler)** | `Monitor` wrapper ile bölüm getirileri eksiksiz kaydedildi |
| **Bölüm Uzunluğu** | 0.0 | **1024.0 Adım** | Bölüm takibi doğrulandı |

> [!NOTE]
> **Ölçek Uyarısı**: Pilot 1'deki `value_loss` ham birim karedir ($(r - V)^2$). Pilot 2'de ise getiri dinamik standart sapmaya bölündüğünden ($\frac{(r - V)^2}{\sigma_R^2}$) boyutsuz varyans hatasıdır; doğrudan sayısal kıyaslama yerine kararlılık mertebesi esas alınmalıdır.

### B. Validasyon Rejimleri Performansı (Düzeltilmiş 20K ve 100K Checkpoint'leri)
*(50'şer adımlık deterministik validasyon pencereleri; 20K verileri ham JSON'dan düzeltilmiştir)*:

| Rejim | Checkpoint | PPO Güç (W) | PPO Tasarruf | PPO Kayıp | PPO Gecikme | PPO SLA İhlali | SafeFilter Override | OSPF Kayıp | OSPF SLA İhlali |
|---|---|---|---|---|---|---|---|---|---|
| **Low (0.50x)** | **20K** | 2747.7 W | %7.06 | %0.28 | 0.838 ms | %4.0 | %2.0 | %0.00 | %0.0 |
| | **100K** | 2556.7 W | %13.52 | %0.28 | 0.852 ms | %4.0 | %8.0 | %0.00 | %0.0 |
| **Medium (1.10x)** | **20K** | 2881.3 W | %5.88 | %2.57 | 2.397 ms | %14.0 | %36.0 | %1.48 | %8.0 |
| | **100K** | 2766.4 W | %9.63 | %3.54 | 2.910 ms | %16.0 | %44.0 | %1.48 | %8.0 |
| **High (1.85x)** | **20K** | 3144.5 W | %1.32 | %16.55 | 9.945 ms | %60.0 | %80.0 | %16.62 | %62.0 |
| | **100K** | 3138.8 W | %1.50 | %16.55 | 9.945 ms | %60.0 | %76.0 | %16.62 | %62.0 |
| **Burst (2.50x)** | **20K & 100K** | 3751.3 W | %0.00 | %84.06 | 76.519 ms | %100.0 | %100.0 | %84.06 | %100.0 |

---

## 7. Kontrollü QoS Kök Neden ve İyileştirme Deneyleri (Pilot v3 Temeli)

`REVISION_LOG.md` Bölüm 15 kapsamında gerçekleştirilen çevrimdışı ve kontrollü testlerin bulguları aşağıda özetlenmiştir:

### A. SafeFilter Zamanlama ve Kredi Ataması Maskelemesi
- **1-Adım Telemetri Gecikmesi**: SafeFilter güvenlik projeksiyonunu $t-1$ anının telemetrisi üzerinden yapar. Ani trafik artışlarında (örneğin Adım 0'daki 514 Mbps'den Adım 1'deki 3090 Mbps'ye %600 sıçrama), SafeFilter 1 core'u güvenli sanarak onaylar ve omurgada %29.53 kayıp meydana gelir.
- **Öğrenme Maskelemesi**: Yüksek yükte PPO riskli 1-core seçtiğinde SafeFilter eylemi 4-core'a yükseltirse, ağ kurtulur ve PPO'ya filtrelenmiş güvenli durumun ödülü döner (~ -0.86). PPO riskli eylemi için cezalandırılmadığı için SafeFilter'a yaslanmayı öğrenir.

### B. Dinamik Headroom Ampirik Testi (50 Adımlık Medium Dizisi, Seed 60002)
Geleceğe dair hiçbir veri sızıntısı olmaksızın, yalnızca geçmiş telemetri türevine ($t-1$ ile $t-2$ farkı) dayalı dinamik headroom ($h_{\text{dyn}}$) eğitimsiz olarak test edilmiştir:

| Metrik | Sabit Headroom (1.20x) | Dinamik Headroom (Türev Tabanlı) | Değişim / Etki |
|---|---|---|---|
| **Ortalama Paket Kaybı** | **%3.54** | **%3.46** | **-0.08 puan iyileşme** |
| **Ortalama Gecikme** | **2.937 ms** | **2.832 ms** | **-0.105 ms iyileşme** |
| **SLA İhlal Oranı** | %16.0 | %16.0 | Değişmedi (Kenar/Host darboğazı) |
| **SafeFilter Override Oranı** | %42.0 | %46.0 | +4.0 puan (Daha proaktif koruma) |
| **Ortalama Güç Tüketimi** | 2747.3 W | 2779.6 W | **+32.3 W (%1.1 ek güç maliyeti)** |

### C. Override Cezası Seçenekleri (0.0, -2.0, -5.0)
SafeFilter müdahale ettiğinde PPO'ya override cezası verilmesi seçeneği kod seviyesinde doğrulanmıştır:
- **Ağırlık 0.0 (Temel)**: Net Ödül = -0.8577 (Ceza yok).
- **Ağırlık 2.0 (-2 Ceza)**: Net Ödül = -2.8577 ($\Delta = -2.0$).
- **Ağırlık 5.0 (-5 Ceza)**: Net Ödül = -5.8577 ($\Delta = -5.0$).

> [!WARNING]
> **Önemli Kapsam ve Kısıtlama Uyarısı**:
> - **Yalnızca 50 Adımlık Tek Validasyon Senaryosu**: Yukarıdaki dinamik headroom kazanımları (%0.08 kayıp ve 0.105 ms gecikme düşüşü), yalnızca tek bir 50 adımlık Medium yük validasyon dizisine (Seed 60002) aittir. Diğer trafik rejimlerine veya genelleştirilmiş ağ durumlarına doğrudan genellenemez.
> - **Çevrimdışı ve Eğitimsiz Simülasyon**: Bu iyileştirmeler mevcut PPO v2 checkpoint'i (100K) üzerinde çevrimdışı test edilmiştir. **PPO v3 eğitimiyle uçtan uca değerlendirilmemiştir; eğitimsiz ortamda dinamik headroom'un öğrenme kararlılığı ve politika yakınsaması sağladığı iddia edilemez.**

### D. PPO v3 Öncesi Denetim ve Değerlendirme Altyapısı Düzeltmeleri

PPO v3 eğitimine hazırlık sürecinde deneysel altyapı ve metrik tutarlılığı güçlendirilmiştir:
- **SLA İhlal Eşiği Uyumu**: Değerlendirme betiklerindeki ortam sözleşmesinden 100 kat daha katı olan yapay `1e-4` (%0.01) paket kaybı kontrolü kaldırılmış; `GreenNetworkEnv` sınıfının resmi SLA tanımı olan `s_info["sla_violation"]` (paket kaybı > %1.0 veya ortalama gecikme > 3.5 ms) tüm değerlendirme akışlarına doğrudan bağlanmıştır.
- **Aktif VecNormalize Değerlendirme Entegrasyonu**: Checkpoint'lerle birlikte kaydedilen `VecNormalize` istatistiklerinin (`vec_norm.normalize_obs(obs)`) politika çıkarımında dondurulmuş (`training=False, norm_reward=False`) olarak fiilen uygulanması sağlanmış; simülatörün ham Gymnasium fiziksel telemetrisi (enerji, gecikme, paket kaybı) bozulmadan korunmuştur.
- **Eğitim Tohum Havuzu İzolasyonu**: `src/env/green_network_env.py` içinde `TRAIN_SEED_LIMIT = 50_000` olarak sabitlenerek eğitim rastlantısallığı `[0, 50000)` aralığına kilitlenmiş; sabit validasyon (`60001..60004`) ve test (`70001..70004`) rejimleriyle herhangi bir veri/tohum sızıntısı kesin olarak engellenmiştir.

---

## 8. Hibrit Veri Merkezi Trafiği (`hybrid_dc`), Doğrulanmış Bundle ve Görülmemiş Test Split Bulguları

Gerçek veri merkezi dinamiklerini simüle etmek amacıyla `src/data/dc_traffic_loader.py`, `src/network/traffic.py` ve `src/agents/hybrid_dc_pipeline.py` modülleriyle iki aşamalı bir hibrit trafik ve değerlendirme hattı kurulmuştur:

### A. Veri Kaynakları, Yerellik ve Sızıntısız Split Tasarımı
- **Ampirik Akış Boyutu CDF'leri (`empirical-traffic-gen-master`):** `DCTCP_CDF` (Web Search, 0–30 MB), `VL2_CDF` (Data Mining, 0–1 GB) ve `FB_CDF` (Facebook/Hadoop, 0–1 MB) dosyaları parçalı doğrusal ters-CDF örneklemesiyle (`EmpiricalFlowCDF`) okunur; büyük (elephant) akışlar çok adımlı kalıcı ömürlerle (`4–12` adım) simülasyonda taşınır.
- **Küme Zamansal İzleri (`clusterdata-master`):** Sınırlı akış (bounded streaming) okuyucuları `pai_job_no_estimate_100K.csv` (7.7 gün, 2.207 adet 5 dakikalık pencere), `qps.tar.gz` (diskten açmadan doğrudan akış) ve `lora_request_trace.csv` izlerini normalize edilmiş günlük yük çarpanı, ani patlama (burst) bayrakları ve deterministik SHA-256 host ağırlıklarına dönüştürür.
- **Fat-Tree Hiyerarşik Yerelliği (`LocalityConfig`):** `k=4` ve `k=6` için doğrudan **raf içi (`intra_rack`)**, **pod içi (`intra_pod`)** ve **podlar arası (`inter_pod`)** eşleştirme yapılır; WAN topolojileri (`Abilene`, `NSFNET`) için düz/WAN eşleştirmesine sorunsuz geçilir.
- **Sızıntısız Kronolojik Split + Embargo + Seed İzolasyonu:** Kronolojik izler `train (%70)` / `val (%15)` / `test (%15)` olarak ayrılır; sınırlar arasına `embargo_steps=4` (20 dk) tampon boşluğu bırakılır ve ayrık seed aralıkları (`train: [0, 50_000)`, `val: [60_000, 70_000)`, `test: [70_000, 80_000)`) zorunlu tutulur.

### B. Doğrulanmış Checkpoint Paketleri ve `PolicyBridge` Uyumluluğu
- **PPO (`30.208` adım, CPU, `val` seçimi `20.000`. adım):** `artifacts/hybrid_dc_step2/ppo_hybrid_dc_fattree_k4.zip` (`model` + `vecnormalize.pkl` + SHA-256 `metadata.json`, `policy_origin: pure_ppo`).
- **DQN (`20.000` adım, CPU, `val` seçimi `10.000`. adım):** `artifacts/hybrid_dc_step2/dqn_hybrid_dc_fattree_k4.zip` (`model` + `replay_buffer.pkl` + SHA-256 `metadata.json`, `policy_origin: pure_dqn`).
- Her iki doğrulanmış paket, harici Mininet/Ryu bağımlılığı olmadan saf Python `src/sdn/policy_bridge.py` (`TelemetryCollector` + `PolicyBridge.decide/make_plan/verify_plan`) üzerinden çalıştırılarak tüm host çiftlerinde erişilebilirlik ve döngüsüzlük açısından doğrulanmıştır (`all_plans_verified=True`).

### C. Görülmemiş `test` Split Kıyaslama Sonuçları (`Seeds [70_000, 80_000)`, Global Pencereler `[1876, 2207)`)
4 sabit rejim (`Low_WebSearch`, `Normal_HybridDC`, `Heavy_DataMining`, `Burst_HybridDC` — toplam 240 adım, özdeş seed ve trafik akışları) ortalaması (`artifacts/hybrid_dc_step2/step2_hybrid_dc_report.json`):

| Politika | Ort. Güç (W) | Enerji Tasarrufu (%) | Ort. Gecikme (ms) | P95 Gecikme (ms) | Paket Kaybı (%) | SLA İhlali (%) | SafeFilter Override (%) | Switch Toggle | Ort. Epizot Ödülü |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OSPF** | 3191.69 | 0.00% | 14.238 | 31.097 | 22.4720% | 50.41% | 0.00% | 0 | -8153.86 |
| **Static Heuristic** | 2984.36 | 6.48% | 15.415 | 35.761 | 24.3954% | 54.17% | 0.00% | 258 | -8489.97 |
| **Threshold** | 2947.04 | 7.94% | 15.050 | 35.563 | 24.5697% | 56.25% | 0.00% | 94 | -8161.73 |
| **PPO (Raw)** | 2974.68 | 6.91% | 15.244 | 35.522 | 25.0153% | 55.42% | 0.00% | 265 | -8450.37 |
| **PPO + SafeFilter** | 3117.76 | 2.39% | 14.358 | 32.288 | 22.6439% | 51.25% | 53.33% | 124 | -8057.95 |
| **DQN (Raw)** | 2918.40 | 8.84% | 15.439 | 36.326 | 25.2179% | 59.58% | 0.00% | 180 | -8349.34 |
| **DQN + SafeFilter** | 3086.09 | 3.42% | 14.448 | 32.356 | 22.8281% | 52.50% | 50.00% | 132 | **-8024.08** |

> [!NOTE]
> **Özet Yorum:** `DQN + SafeFilter` (`-8024.08`) ve `PPO + SafeFilter` (`-8057.95`) görülmemiş test split'inde tüm baz çizgilerden daha yüksek toplam ödül üretmiştir. `Low_WebSearch` rejiminde `DQN + SafeFilter` **%7.62** enerji tasarrufu sağlarken paket kaybını OSPF ile neredeyse özdeş (`2.02%` vs `2.00%`) tutmuştur. `Burst_HybridDC` rejiminde ise 1 Gbps Fat-Tree `k=4` bağlantıları OSPF altında dahi doygunluğa ulaştığından her iki SafeFilter politikası anında tam kapasiteye geçerek sıfır ek kayıp/gecikme üretmiştir.

---

## 9. Akademik Sınırlar ve Bilinen Kısıtlar

1. **Donanım Doğrulaması Yoktur**: Güç modeli (IEEE 802.3az EEE/LPI, 12W aktif, 1W LPI, 0W uyku) analitik bir simülasyondur; fiziksel wattmetre veya gerçek anahtar donanımında ölçülmemiştir.
2. **Genel `best_model.zip` Bulunmamaktadır**: Projenin katı güvenlik kriterleri (`overall_loss <= 1.5%`, `burst_loss <= 2.5%`, `overall_sla <= 5.0%`) aşırı yük stres testleri nedeniyle karşılanamadığından hiçbir checkpoint yanıltıcı şekilde en iyi model olarak kopyalanmamıştır (`best_checkpoint_step = null`).
3. **Burst ve High Rejimlerinde Fiziksel Aşırı Yük**: Fat-Tree k=4 topolojisinin toplam omurga kapasitesi 16 Gbps'dir. Burst senaryosunda (intensity 2.50) üretilen talep 20–40 Gbps seviyesine çıktığından, %84.06'lık kayıp fiziksel bir kaçınılmazlıktır.
4. **OSPF Referansında da SLA İhlali Mevcuttur**: OSPF tüm çekirdekleri sürekli açık tutmasına rağmen, Medium rejiminde sentetik akışların aynı 1 Gbps kenar/host portuna yığılması nedeniyle **%1.48 paket kaybı ve %8.0 SLA ihlali** üretmektedir. Bu kayıp yönlendirme politikasından bağımsız kenar kapasite kısıtıdır.
5. **Ödül Karşılaştırması Uyarısı**: `controlled_safefilter_experiment.py` veya `REVISION_LOG.md` içindeki farklı başlangıç koşullarına veya adımlarına ait yaklaşık ödül değerleri tek bir homojen deneyin doğrudan çıktısı olarak yorumlanmamalıdır; adım bağlamı dikkate alınmalıdır.

---

## 10. Teknik Revizyon Günlüğü

Projenin tüm deneysel kronolojisi, matematiksel hata düzeltmeleri ve kök neden analizleri aşağıdaki teknik günlükte kayıt altına alınmıştır:

🔗 **[REVISION_LOG.md — Teknik Revizyon ve Deney Geçmişi](REVISION_LOG.md)**

Öne çıkan son bölümler:
- **Bölüm 13**: Fat-Tree k=4 PPO v2 İkinci Pilot Eğitimi (VecNormalize, Monitor entegrasyonu, value loss stabilizasyonu).
- **Bölüm 14**: Fat-Tree k=4 PPO v2 QoS Bozulması Kök Neden Analizi (Telemetri gecikmesi, kenar darboğazı, switch toggles doğrulaması).
- **Bölüm 15**: Fat-Tree k=4 QoS Kök Neden Doğrulaması ve İyileştirme Deneyleri (Kontrollü SafeFilter ON/OFF, dinamik headroom ampirik testi, override cezası seçenekleri ve Pilot v3 temeli).
- **Bölüm 16**: PPO v3 Öncesi Kod Denetimi, Değerlendirme ve Veri İzolasyonu Düzeltmeleri (SLA eşik uyumu, VecNormalize aktif değerlendirme entegrasyonu, SafeFilter telemetri standardizasyonu, arıza zamanlaması düzeltmesi ve [0, 50000) eğitim tohum havuzu izolasyonu).

---

## 11. Proje Dizin Yapısı

```text
GreenNet-RL/
├── src/
│   ├── env/
│   │   └── green_network_env.py       # Gymnasium ağ simülasyon ortamı, ödül motoru & SafeFilter
│   ├── network/
│   │   ├── topology.py                # FatTree (k=4, k=6), Abilene ve NSFNET modelleri
│   │   ├── power_model.py             # EEE/LPI, şasi uyku ve geçiş enerjisi modeli
│   │   └── traffic.py                 # Sentetik ve hibrit DCN (ampirik CDF + yerellik) trafik üretici
│   ├── data/
│   │   ├── abilene_loader.py          # SNDlib Abilene gerçek trafik matrisi yükleyici
│   │   └── dc_traffic_loader.py       # Ampirik CDF, clusterdata akış okuyucu & sızıntısız split yöneticisi
│   ├── agents/
│   │   ├── rl_agent.py                # Stable-Baselines3 PPO & DQN sarıcıları
│   │   ├── checkpoint_bundle.py       # SHA-256 doğrulamalı çoklu dosya checkpoint bundle motoru
│   │   ├── hybrid_dc_pipeline.py      # Hibrit DCN eğitim, validasyon seçimi, test benchmark & PolicyBridge testi
│   │   ├── safety.py                  # SafeAgent ve TelemetrySafetyFilter güvenlik katmanları
│   │   ├── evaluate.py                # Birleşik metrik motoru ile değerlendirme yardımcıları
│   │   └── baselines.py               # OSPF/ECMP, Static Diurnal ve Threshold ajanları
│   ├── sdn/
│   │   ├── policy_bridge.py           # Saf Python OpenFlow telemetri -> karar -> erişilebilirlik plan köprüsü
│   │   ├── controller.py              # SDN denetleyici yardımcıları
│   │   └── mininet_exporter.py        # İsteğe bağlı Mininet topoloji dışa aktarıcı
│   └── web/
│       └── server.py                  # FastAPI & WebSocket telemetri sunucusu
├── scripts/
│   ├── train_and_benchmark_hybrid_dc.py # Adım 2: Hibrit DCN PPO/DQN eğitim & unseen test benchmark CLI
│   ├── train_pilot_fattree_k4.py      # Fat-Tree k=4 PPO eğitim ve validasyon betiği
│   ├── train_pilot_abilene.py         # SNDlib Abilene PPO pilot eğitimi
│   ├── diagnose_k4_qos.py             # Checkpoint ve adım bazında QoS teşhis betiği
│   ├── controlled_safefilter_experiment.py # Kontrollü SafeFilter & dinamik headroom testi
│   ├── verify_checkpoint_tables.py    # Checkpoint JSON doğrulama yardımcısı
│   └── benchmark_ppo_device.py        # CPU vs. GPU eğitim hız karşılaştırması
├── tests/
│   ├── test_dc_hybrid_traffic.py      # Ampirik CDF, clusterdata, Fat-Tree yerellik ve split izolasyon testleri
│   ├── test_hybrid_dc_step2.py        # Adım 2 PPO/DQN eğitim, bundle, unseen test ve PolicyBridge testleri
│   ├── test_checkpoint_bundle.py      # SHA-256 bundle doğrulama, geri alma ve uyumluluk testleri
│   ├── test_rl_correctness.py         # RNG izolasyonu, resume/warm-start ve ödül yönü testleri
│   └── test_metrics_engine.py         # Birleşik enerji, gecikme ve karbon metrik testleri
├── models/                            # Önceden eğitilmiş temel SB3 modelleri (.zip)
├── artifacts/                         # Yeni deneylerin yalıtılmış doğrulanmış bundle ve JSON raporları (hybrid_dc_step2/)
├── results/                           # Tarihsel doğrulanmış deney sonuçları (JSON/grafikler)
├── run.py                             # Ana simülatör ve web sunucu başlatıcı
├── requirements.txt                   # Proje bağımlılıkları
├── REVISION_LOG.md                    # Ayrıntılı teknik revizyon ve deney günlüğü
└── README.md                          # Proje ana tanıtım ve araştırma dokümanı
```

---

## 12. Geliştirme Yol Haritası

```mermaid
timeline
    title GreenNet-RL Araştırma ve Geliştirme Süreci
    19 Ekim 2026 : SNDlib Abilene Veri Entegrasyonu : Kronolojik Train-Val-Test bölmesi : Ağ topolojisi ve gerçek veri hattı
    23 Ekim 2026 : Abilene 100K Pilot ve Kök Neden : Router uyku kısıtları : Fat-Tree k=4 PPO v1 İlk Pilot (Value loss 1.07e8)
    24 Ekim 2026 : Fat-Tree k=4 PPO v2 Pilot : VecNormalize ve Monitor ile stabilizasyon : QoS kök neden analizi ve çevrimdışı dinamik headroom testleri
    Aralık 2026 : REV-05 & Hibrit DCN (Adım 1-2) : SHA-256 doğrulamalı checkpoint bundle ve RNG izolasyonu : Ampirik CDF + clusterdata hibrit trafiği : Sıfırdan PPO & DQN eğitimi, PolicyBridge doğrulaması ve unseen test benchmark
    Gelecek Aşama : Uzun Ufuklu Eğitim ve Ölçekleme : 100K+ adım hibrit DCN eğitimi : Fat-Tree k=6 ölçekleme analizi ve BLOCKER-3/RL-05 telemetri hizalaması
```

---

## Lisans ve Atıf

Bu proje akademik araştırma ve eğitim amaçlı bir açık kaynak prototipidir. Kod tabanı araştırma ve eğitim amaçlı incelemeye açıktır. SNDlib Abilene ağ topolojisi ve trafik matrisleri Yin Zhang ve Zuse Institute Berlin (ZIB) SNDlib veri kullanım ve atıf koşullarına tabidir.
