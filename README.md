# GreenNet-RL 🌿

**Pekiştirmeli Öğrenme (RL) ve Nedensel Güvenlik Kalkanı (`SafeFilter`) ile Enerji ve Karbon Duyarlı Akıllı Veri Merkezi Ağ Optimizasyonu**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
[![Tests: 255/255 Passing](https://img.shields.io/badge/Tests-255%2F255%20Passing-10B981?logo=pytest&logoColor=white)](tests/)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![REV-05 SHA-256 Verified](https://img.shields.io/badge/Bundles-REV--05%20SHA--256%20Verified-059669)](src/agents/checkpoint_bundle.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](https://opensource.org/licenses/MIT)

**GreenNet-RL**, modern veri merkezi ağlarında (Fat-Tree $k=4$, $k=6$) ve geniş alan omurga ağlarında (NSFNET) gece ve düşük trafik saatlerinde boşa çalışan omurga anahtarlarını (core switches) Hizmet Kalitesi (QoS: gecikme $\le 3.5\text{ ms}$, paket kaybı $\le \%1.0$) sınırlarını ihlal etmeden otonom olarak hızlı uyanabilen düşük güç moduna (**8W Fast-Wake Standby**) ve portlarını **IEEE 802.3az EEE/LPI** durumuna geçiren yapay zekâ tabanlı bir **Dijital İkiz Simülatörü, SDN Kontrol Düzlemi ve Canlı Telemetri Arenası**dır. Sistem; Stable-Baselines3 (**PPO** ve **DQN**) ajanlarını nedensel bir güvenlik filtresi (**`SafeFilter`**), kriptografik **SHA-256 model doğrulama altyapısı (`REV-05`)** ve yayımlanmış ampirik veri merkezi trafik dağılımları (**`hybrid_dc`**) ile birleştirir.

---

## İçindekiler
1. [Problem, Çözüm ve Sosyal Katkı (Neden GreenNet-RL?)](#1-problem-çözüm-ve-sosyal-katkı-neden-greennet-rl)
2. [Sistem Mimarisi ve Temel Yetenekler](#2-sistem-mimarisi-ve-temel-yetenekler)
3. [Hızlı Başlangıç (3 Farklı Çalıştırma Yolu)](#3-hızlı-başlangıç-3-farklı-çalıştırma-yolu)
4. [Bilimsel Deney Sonuçları ve Grafikler](#4-bilimsel-deney-sonuçları-ve-grafikler)
5. [Doğrulanmış Model Paketleri (`models/`) ve Yapılandırma (`config.json`)](#5-doğrulanmış-model-paketleri-models-ve-yapılandırma-configjson)
6. [Ekip İçi Geliştirme, Eğitim ve Test Rehberi](#6-ekip-içi-geliştirme-eğitim-ve-test-rehberi)
7. [Bilimsel Sınırlar ve Lisans](#7-bilimsel-sınırlar-ve-lisans)

---

## 1. Problem, Çözüm ve Sosyal Katkı (Neden GreenNet-RL?)

### Problem: Veri Merkezlerindeki Görünmez "Boşta Çalışma" İsrafı
Kurumsal veri merkezi ağları, yılın en yoğun pik anlarını (flash-crowd / mikro-patlama) karşılayacak şekilde aşırı yedekli (over-provisioned) tasarlanır. Ancak gerçek üretim kümelerinde ortalama ağ kullanımı çoğu zaman kapasitenin **%15–%40** bandında seyreder:
- **Enerji Körlüğü (OSPF / ECMP):** Standart yönlendirme protokolleri trafiği tüm omurga anahtarlarına eşit yayar. Bir kurumsal anahtar şasisi hiç paket taşımasa bile salt açık kalmak için anma gücünün **~%60'ını** (`140 W` şasi taban gücü + aktif port başına `12 W`) tüketir. Gece saatlerinde dahi tüm omurga %100 güç çekmeye devam eder.
- **Statik Eşiklerin Çöküşü:** Basit kural veya eşik (threshold) tabanlı kapama yöntemleri, veri merkezlerine özgü ağır kuyruklu fil akışlarını (elephant flows) ve ani yük sıçramalarını öngöremez; yanlış anda omurga kapatarak paket kaybını ve kuyruk gecikmesini patlatır.

### Çözüm: RL + Nedensel `SafeFilter` Kalkanı
GreenNet-RL, enerji tasarrufu ile ağ güvenliği arasındaki bu gerilimi iki kademeli hibrit bir kontrol mimarisiyle çözer:
1. **Öğrenen Politika (PPO & DQN):** Ağın aktif bağlantı doluluklarını, uyku/uyanma durumlarını ve geçmiş trafik eğimini izleyerek trafiği minimum sayıda omurga anahtarına konsolide eder; boşa çıkan şasileri `140 W` yerine **`8 W` hızlı bekleme (fast-wake standby)** moduna alır.
2. **Nedensel Güvenlik Kalkanı (`SafeFilter` — `RL-05`):** Yapay zekânın önerdiği her ham eylem (`requested_action`), ağa uygulanmadan önce **gelecekten veri sızdırmayan** (yalnızca `t` ve `t-1` telemetrisini kullanan) deterministik bir topoloji ve kapasite simülasyonundan geçirilir. Önerilen eylem bağlantı kopukluğu, `%85` üstü hat doyumu (`safety_headroom = 1.25`) veya SLA aşımı riski taşıyorsa, `SafeFilter` kararı milisaniyeler içinde **en az güç tüketen güvenli üst eyleme** yükseltir (`action_overridden = True`). Ani trafik patlamalarında (Burst) tüm omurga anında tam kapasiteye açılarak **sıfır ek paket kaybı** garanti edilir.

### Sosyal ve Çevresel Katkı (Karbon Ayak İzinin Azaltılması)
Ağ donanımında tasarruf edilen her Watt, doğrudan şebeke karbon salınımını ve veri merkezi soğutma yükünü (PUE çarpanı) azaltır:
- GreenNet-RL, şebeke karbon yoğunluğunu (`420 gCO₂/kWh` referans profili) temel alarak **anlık önlenen emisyonu (`g CO₂/saat`)**, **günlük karbon kazancını (`kg CO₂/gün`)** ve kümülatif tasarrufu canlı olarak hesaplar ve web panelinde sergiler.
- Ayrıca `config.json` içindeki isteğe bağlı **Karbon Duyarlı Ödül Modu (`carbon_aware_enabled`)** sayesinde, elektrik şebekesinin fosil yakıt ağırlıklı ("kirli") olduğu saatlerde enerji israf cezası dinamik olarak artırılarak ajanın karbon-yoğun dönemlerde daha agresif tasarruf yapması teşvik edilebilir.

---

## 2. Sistem Mimarisi ve Temel Yetenekler

### Uçtan Uca Mimari Akış

```text
+-----------------------------------------------------------------------------------+
| 1. AMPİRİK VERİ MERKEZİ TRAFİĞİ (src/data/dc_traffic_loader.py & traffic.py)      |
|    • Akış Boyutu CDF'leri : Microsoft DCTCP (Web), VL2 (Data Mining), FB_Hadoop   |
|    • Küme Zaman Serisi    : Alibaba pai_jobs günlük (diurnal) & burst zarfı       |
|    • Sızıntısız İzolasyon : %70 Train / %15 Val / %15 Test (embargo_steps = 4)    |
|    • Ayrık Tohum Havuzları: Train [0,50K) | Val [60K,70K) | Test [70K,80K)        |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 2. MODÜLER GYMNASIUM AĞ ORTAMI (src/env/green_network_env.py)                     |
|    • FlowRoutingEngine : Durumsuz ECMP yönlendirme, darboğaz ve ağırlıklı P95/P99 |
|    • NetworkPowerModel : 140W Aktif / 8W Uyku, 350J (2.5s) Uyanma, IEEE 802.3az   |
|    • GreenRewardEngine : Enerji - Omurga İsrafı - Gecikme - Kayıp - Flapping      |
|                          (+ Opsiyonel Karbon Yoğunluğu Çarpanı: carbon_multiplier)|
+-----------------------------------------+-----------------------------------------+
                                          | Gözlem Vektörü s_t (Nedensel: t ve t-1)
                                          v
+-----------------------------------------------------------------------------------+
| 3. DOĞRULANMIŞ RL AJANI & NEDENSEL SAFEFILTER (src/agents/)                       |
|    • REV-05 Bundle     : SHA-256 doğrulamalı PPO (+VecNormalize) & DQN (+Replay)  |
|    • Nedensel Kalkan   : Ham eylem a_raw -> Kapasite/SLA Testi -> Güvenli Eylem   |
+--------------------+-----------------------------------------+--------------------+
                     |                                         |
                     v                                         v
+----------------------------------------+   +--------------------------------------+
| 4A. SDN KONTROL DÜZLEMİ (src/sdn/)     |   | 4B. CANLI WEB ARENASI (src/web/)     |
| • PolicyBridge (Saf Python OpenFlow)   |   | • FastAPI SEC-02 Lifespan & Kilitler |
| • Ryu OpenFlow 1.3 Denetleyici         |   | • Canlı RL vs OSPF Kafa Kafaya Arena |
| • Mininet Topoloji Dışa Aktarıcı       |   | • 60 FPS Topoloji & AI Karar Paneli  |
+----------------------------------------+   +--------------------------------------+
```

### Desteklenen Ağ Topolojileri (`TopologyFactory`)

Üç topolojinin tamamı önceden eğitilmiş, SHA-256 doğrulamalı REV-05 PPO paketleriyle birlikte gelir ve canlı web arayüzünden tek tıkla değiştirilebilir:

| Topoloji Kodu | Mimari Yapı | Anahtarlama Katmanları | Bağlantı & Kapasite | Gözlem / Eylem Uzayı | Canlı Demo & Paket Durumu |
|---|---|---|---|---|---|
| **`fattree_k4`** | 20 Switch, 16 Sunucu (36 Düğüm) | 4 Core, 8 Aggregation, 8 Edge | 48 Link × 1 Gbps (16 Gbps bisection) | `Box(55,)` / `Discrete(8)` | **Hazır** (Doğrulanmış PPO & DQN) |
| **`fattree_k6`** | 45 Switch, 54 Sunucu (99 Düğüm) | 9 Core, 18 Aggregation, 18 Edge | 162 Link × 1 Gbps (54 Gbps bisection) | `Box(174,)` / `Discrete(8)` | **Hazır** (Doğrulanmış PPO) |
| **`nsfnet`** | 14 Router, 14 Uç Düğüm (28 Düğüm) | 4 Core Transit, 4 Agg, 6 Edge | 35 Link × 1 Gbps (21 WAN omurga + 14 uç) | `Box(42,)` / `Discrete(8)` | **Hazır** (Doğrulanmış PPO) |

---

## 3. Hızlı Başlangıç (3 Farklı Çalıştırma Yolu)

### Yol 1 — Yerel Python Kurulumu (Geliştirici ve Jüri İncelemesi)

**Gereksinimler:** Python **3.10 – 3.12** (Python 3.12 önerilir). Harici veri seti indirmeye veya Mininet kurmaya **gerek yoktur**; tüm ampirik CDF'ler ve doğrulanmış model paketleri depo içinde hazırdır.

```powershell
# 1. Depoyu RL_v3 dalıyla klonlayın ve proje dizinine geçin
git clone -b RL_v3 https://github.com/ozkn-sefa/GreenNet-RL.git
cd GreenNet-RL

# 2. Sanal ortam oluşturun ve etkinleştirin (Windows PowerShell)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
# (Linux / macOS için: python3 -m venv .venv && source .venv/bin/activate)

# 3. Bağımlılıkları kurun
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Canlı simülatör ve web telemetri sunucusunu başlatın
python run.py --host 127.0.0.1 --port 8000
```

#### Tarayıcıda Canlı Demo Adımları (`http://127.0.0.1:8000`)
1. Tarayıcınızda **`http://127.0.0.1:8000`** adresini açın. Sol üstteki yeşil durum göstergesinin **Canlı Simülasyon (Bağlı)** olduğunu ve **`🤖 PPO Politikası`** modunun aktif başladığını göreceksiniz.
2. **Topoloji Değiştirme:** Üst menüdeki **Topoloji** açılır listesinden `Fat-Tree k=4`, `Fat-Tree k=6 (9 Omurga, 54 Sunucu)` ve `NSFNET WAN` arasında geçiş yapın. Her geçişte ilgili topolojinin SHA-256 doğrulamalı PPO modeli sıfır kesintiyle yüklenir; sol üst rozet (`K=4 VERİ MERKEZİ`, `K=6 VERİ MERKEZİ`, `NSFNET OMURGA`) ve `Omurga (Core) Durumu` kartındaki aktif/uyuyan çekirdek hapları dinamik güncellenir.
3. **Gece Tasarrufu Testi:** Üst bardan **`🌙 Gece (%35)`** butonuna tıklayın. RL ajanının fazla omurga anahtarlarını `8W` uyku moduna alışını, **Switch Uyku Tasarrufu (%)** ve **Önlenen CO₂ Salınımı (`g CO₂/saat`)** kartlarının yükselişini izleyin.
4. **Ani Trafik Patlaması (SLA Kalkanı) Testi:** **`⚡ Ani Patlama (Burst)`** butonuna tıklayın. `SafeFilter` ve RL politikasının uyuyan omurgaları anında uyandırarak gecikme ve kaybı OSPF referans sınırında tuttuğunu gözlemleyin.
5. **Kafa Kafaya Kıyaslama & AI İç Sesi:** **`🤖 PPO Politikası`** ile **`⚡ OSPF (Tümü Açık)`** arasında geçiş yaparak Watt farkını canlı görün; sağ üstteki **`AI Karar Paneli`** butonuna tıklayarak modelin her adımda *neden* anahtar uyuttuğunu veya uyandırdığını doğal dil açıklamalarıyla takip edin.

---

### Yol 2 — Tek Komutla Docker Kurulumu (Sıfır Ortam Bağımlılığı)

Bilgisayarınızda Python veya kütüphane kurulumu yapmadan, tüm 3 topoloji ve doğrulanmış REV-05 model paketleriyle kapsayıcı (container) içinde çalıştırmak için:

```bash
docker compose up --build
```

- Kapsayıcı `python:3.12-slim` tabanlıdır, yerleşik `HEALTHCHECK` içerir ve `8000` portunu yayınlar.
- Başladıktan sonra doğrudan **`http://127.0.0.1:8000`** adresine gidin. Durdurmak için `Ctrl+C` veya `docker compose down` kullanabilirsiniz.

---

### Yol 3 — Ekip İçi / Jüri İçin Canlı Bağlantı Paylaşımı

Sunum sırasında simülasyonu kendi bilgisayarınızda çalıştırıp ekip arkadaşlarınızın veya jüri üyelerinin kendi telefon/bilgisayarlarından canlı arayüze bağlanmasını sağlamak için iki pratik yöntem mevcuttur:

1. **Aynı Wi-Fi / Yerel Ağ (LAN) Üzerinden Paylaşım:**
   ```powershell
   python run.py --host 0.0.0.0 --port 8000
   ```
   Bilgisayarınızın yerel IP adresini (`ipconfig` $\rightarrow$ örn. `192.168.1.42`) paylaşın; aynı ağdaki herkes `http://192.168.1.42:8000` adresinden canlı simülasyonu izleyebilir.

2. **İnternet Üzerinden Geçici HTTPS Demo Linki (Cloudflare Quick Tunnel):**
   Sunucu `127.0.0.1:8000` üzerinde çalışırken ikinci bir terminal açıp hesap gerektirmeyen tek komutu çalıştırın:
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:8000
   ```
   Terminalde üretilen `https://<rastgele-ad>.trycloudflare.com` bağlantısını jüri veya ekip ile paylaşabilirsiniz (WebSocket `/ws/telemetry` akışı HTTPS üzerinden sorunsuz `wss://` olarak çalışır).

---

## 4. Bilimsel Deney Sonuçları ve Grafikler

Tüm değerlendirmeler eğitim (`train: [0, 50.000)`) ve model seçimi (`val: [60.000, 70.000)`) aşamalarından tamamen izole edilmiş **hiç görülmemiş `test` tohumları (`[70.000, 80.000)`)** ve kronolojik `embargo_steps = 4` ayrımıyla elde edilmiştir.

### A. Çoklu-Tohum İstatistiksel Karşılaştırma (`REV-08` — 5 Tohum, `mean ± std`)

`results/rev08_multiseed_summary.json` çıktısından alınan, `fattree_k4` topolojisinde **5 bağımsız test tohumu (`70001..70005`) $\times$ 3 trafik senaryosu (`low_load`, `normal_diurnal`, `high_load`) $\times$ 60 adım = politika başına 15 eşleşmiş bölüm** sonuçları:

| Politika / Algoritma | Köken (`provenance`) | Toplam Enerji (kWh) | OSPF'e Göre Tasarruf (%) | Karbon Kazancı (kg CO₂) | Ort. Gecikme (ms) | Paket Kaybı (%) | SLA İhlali (%) | Switch Toggles |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **OSPF / ECMP (Referans)** | `baseline` | `36.217 ± 1.016` | `0.00 ± 0.00%` | `0.000 ± 0.000` | `2.896 ± 2.974` | `5.54 ± 7.94%` | `5.56 ± 6.69%` | `0.0 ± 0.0` |
| **Static Heuristic** | `baseline` | `33.391 ± 0.980` | `7.81 ± 0.27%` | `1.187 ± 0.041` | `3.218 ± 3.296` | `6.22 ± 8.44%` | `6.67 ± 7.94%` | `13.6 ± 4.4` |
| **Threshold (Eşik)** | `baseline` | `31.495 ± 1.488` | `13.08 ± 1.68%` | `1.983 ± 0.206` | `3.851 ± 3.559` | `8.04 ± 9.94%` | `10.89 ± 12.55%` | `12.5 ± 9.9` |
| **PPO (Raw)** | `pure_ppo` | `32.944 ± 2.139` | `9.12 ± 3.56%` | `1.374 ± 0.501` | `3.617 ± 3.429` | `6.84 ± 9.07%` | `10.11 ± 12.19%` | `97.3 ± 57.4` |
| **PPO + SafeFilter** | `shielded_rl` | `33.355 ± 2.477` | **`8.01 ± 4.34%`** | **`1.202 ± 0.624`** | **`3.336 ± 3.165`** | **`6.33 ± 8.56%`** | **`6.11 ± 7.17%`** | `80.9 ± 54.1` |
| **DQN (Raw)** | `pure_dqn` | `33.543 ± 1.884` | `7.45 ± 2.64%` | `1.123 ± 0.377` | `3.143 ± 3.170` | `6.09 ± 8.31%` | `5.56 ± 6.69%` | `13.7 ± 10.4` |
| **DQN + SafeFilter** | `shielded_rl` | `33.626 ± 1.895` | **`7.22 ± 2.66%`** | **`1.088 ± 0.382`** | **`3.139 ± 3.169`** | **`6.09 ± 8.31%`** | **`5.44 ± 6.65%`** | **`13.8 ± 9.5`** |

- **Temel Çıkarım:** Reaktif `Threshold` ajanı enerji tasarrufu uğruna SLA ihlalini **%10.89**'a (neredeyse iki katına) fırlatırken; **`PPO + SafeFilter`** SLA ihlalini `%10.11` $\rightarrow$ **`%6.11`** seviyesine çekerek **`%8.01`** net enerji tasarrufu sağlar. **`DQN + SafeFilter`** ise düşük anahtarlama sayısı (`13.8` toggle) ile **`%7.22`** tasarruf üretirken SLA ihlalini OSPF referans çizgisinde (**`%5.44`**) tutar.

---

### B. Unseen `hybrid_dc` Test-Split Benchmark Özeti (240 Adım, Ağır Kuyruklu DCN Stres Testi)

`results/final_hybrid_dc_benchmark.json` çıktısından alınan, Alibaba küme izinin dokunulmamış `test` penceresinde (`[1876, 2207)` dilimleri, tohumlar `70001..70004`, 4 rejim $\times$ 60 adım = **240 adım**, `2.10x` aşırı yük `Burst_HybridDC` stres rejimi dahil) elde edilen toplam sonuçlar:

| Politika / Algoritma | Ort. Güç (W) | Toplam Enerji (kWh) | OSPF'e Göre Tasarruf (%) | Karbon Tasarrufu (kg CO₂) | Ort. Gecikme (ms) | P95 Gecikme (ms) | Paket Kaybı (%) | SLA İhlali (%) | Switch Toggles | SafeFilter Override (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **OSPF (Referans)** | `3191.69` | `153.200832` | `%0.00` | `0.000000` | `14.238` | `31.097` | `%22.4720` | `%50.41` | `0` | `%0.00` |
| **Static Heuristic** | `2989.10` | `143.490295` | `%6.38` | `4.078426` | `15.342` | `35.850` | `%24.4926` | `%54.17` | `284` | `%0.00` |
| **Threshold** | `2947.04` | `141.462298` | `%7.96` | `4.930184` | `15.038` | `35.563` | `%24.5697` | `%56.25` | `94` | `%0.00` |
| **PPO (Raw)** | `2989.90` | `143.535974` | `%6.40` | `4.059240` | `15.137` | `35.342` | `%23.8029` | `%53.33` | `430` | `%0.00` |
| **PPO + SafeFilter** | `3118.77` | `149.708855` | **`%2.38`** | **`1.466630`** | **`14.367`** | **`32.072`** | **`%22.6591`** | **`%51.25`** | `164` | `%71.25` |
| **DQN (Raw)** | `3082.51` | `147.965152` | `%3.57` | `2.198985` | `14.455` | `32.748` | `%22.7580` | `%53.33` | `96` | `%0.00` |
| **DQN + SafeFilter** | `3122.39` | `149.879775` | **`%2.27`** | **`1.394845`** | **`14.361`** | **`32.130`** | **`%22.6456`** | **`%51.25`** | `102` | **`%15.83`** |

- **Düşük Yükte (`Low_WebSearch`, Seed `70001`, `0.55x`):** `PPO + SafeFilter` **`%5.06`** (`2859.13 W` vs OSPF `3012.02 W`), `DQN + SafeFilter` **`%5.00`** (`2861.41 W`) net tasarruf sağlamıştır.
- **Ani Patlama Anında (`Burst_HybridDC`, Seed `70004`, `2.10x + Burst`):** Her iki `SafeFilter` korumalı RL politikası tüm omurga çekirdeklerini tam kapasiteye açarak OSPF ile birebir aynı gecikme (`43.078 ms`) ve kayıp (`%64.8148` fiziksel kenar portu doyumu) değerini yakalamış; **sıfır ek paket kaybı** üretmiştir.

---

### C. Yayın Kalitesinde (300-DPI) Karşılaştırma Grafikleri

#### 1. Enerji – Gecikme – SLA Pareto Ödünleşimi
![Enerji-Gecikme-SLA Pareto Ödünleşimi](results/figures/energy_delay_pareto.png)

#### 2. Trafik Rejimlerine Göre Enerji Tasarrufu (`Low`, `Normal`, `Heavy`, `Burst`)
![Trafik Rejimlerine Göre Enerji Tasarrufu](results/figures/regime_savings_comparison.png)

#### 3. `SafeFilter` QoS Koruması ve Rejim Bazlı Müdahale (Override) Analizi
![SafeFilter QoS Koruması ve Müdahale Oranı](results/figures/safefilter_override_sla_tradeoff.png)

---

## 5. Doğrulanmış Model Paketleri (`models/`) ve Yapılandırma (`config.json`)

### A. Yükseltilmiş REV-05 SHA-256 Model Paketleri (`models/`)

GreenNet-RL, tekil `.zip` dosyalarına körü körüne güvenmez. `src/agents/checkpoint_bundle.py` içindeki `verify_bundle(..., require_metadata=True)` mekanizması; model ağırlıklarını, normalizasyon/tekrar tamponu yan dosyalarını (sidecars), gözlem/eylem uzayı boyutlarını ve topoloji kimliğini yükleme öncesinde **SHA-256** özetleriyle doğrular:

| Paket Arşivi (`models/`) | Topoloji | Algoritma & Köken | Gözlem / Eylem | Doğrulanmış `bundle_id` (SHA-256 Manifest) | Yan Bileşenler (Sidecars) |
|---|---|---|---|---|---|
| `ppo_green_agent_fattree_k4.zip` | `fattree_k4` | `PPO` (`pure_ppo`) | `(55,)` / `8` | `0ea83a13270644479f2bb20d0240d294` | `ppo_green_agent_fattree_k4_vecnormalize.pkl`, `ppo_green_agent_fattree_k4_metadata.json` |
| `ppo_green_agent.zip` *(Varsayılan Arena)* | `fattree_k4` | `PPO` (`pure_ppo`) | `(55,)` / `8` | `20d21edcb8e842ad9156a92dbbb7f0bd` | `ppo_green_agent_vecnormalize.pkl`, `ppo_green_agent_metadata.json` |
| `dqn_green_agent_fattree_k4.zip` | `fattree_k4` | `DQN` (`pure_dqn`) | `(55,)` / `8` | `dbb227e23d3841af8705755ad54d6619` | `dqn_green_agent_fattree_k4_replay_buffer.pkl`, `dqn_green_agent_fattree_k4_metadata.json` |
| `ppo_green_agent_fattree_k6.zip` | `fattree_k6` | `PPO` (`pure_ppo`) | `(174,)` / `8` | `7ad0baf8b3e04f45bb60fc5df1929db8` | `ppo_green_agent_fattree_k6_vecnormalize.pkl`, `ppo_green_agent_fattree_k6_metadata.json` |
| `ppo_green_agent_nsfnet.zip` | `nsfnet` | `PPO` (`pure_ppo`) | `(42,)` / `8` | `59d3447cca2740b3af47ab496937fbc0` | `ppo_green_agent_nsfnet_vecnormalize.pkl`, `ppo_green_agent_nsfnet_metadata.json` |

> **Dürüst Telemetri Garantisi (`RL-04`):** Herhangi bir topoloji için doğrulanmış model paketi eksik veya bozuksa sistem asla rastgele ağ veya gizli sezgisel politika (heuristic) ikame etmez; durumu açıkça `rl_policy_loaded = False` ve `active_policy_type = "UNLOADED"` olarak bildirir.

---

### B. Merkezi Yapılandırma (`config.json`) Özeti

Kök dizindeki `config.json` dosyası `src/config.py` tarafından dosya değişiklik zamanına (`mtime`) duyarlı olarak okunur; kod değiştirmeden tüm simülasyon ve eğitim davranışını yönetir:

| Bölüm | Temel Parametreler ve Varsayılan Değerler | Mühendislik Rolü |
|---|---|---|
| **`power_model`** | `chassis_base_power_w: 140.0`, `switch_sleep_power_w: 8.0`, `port_active_power_w: 12.0`, `port_lpi_power_w: 1.0`, `wakeup_energy_penalty_j: 350.0`, `wakeup_latency_s: 2.5`, `base_carbon_intensity_g_per_kwh: 420.0` | 8W hızlı bekleme şasi modeli, IEEE 802.3az EEE/LPI port ölçeklemesi, uyanma enerji/gecikme cezası ve şebeke karbon yoğunluğu |
| **`environment`** | `default_topology: "fattree_k4"`, `default_link_capacity_mbps: 1000.0`, `step_duration_s: 720.0`, `sla_delay_ms_fattree: 3.5`, `sla_loss_rate: 0.01`, `min_dwell_steps: 3` | MDP adım süresi, Fat-Tree SLA sınırları (`3.5 ms` gecikme, `%1.0` kayıp) ve kararsız aç/kapa (flapping) bekleme eşiği |
| **`reward`** | `energy_weight: 2.5`, `delay_weight: 1.0`, `loss_weight: 5.0`, `carbon_aware_enabled: false`, `carbon_intensity_weight: 0.0`, `carbon_intensity_reference_g_per_kwh: 400.0` | Çok amaçlı ödül ağırlıkları ve opsiyonel **Karbon Duyarlı Ödül** çarpanı (`1 + w * max(0, (CI - ref) / ref)`) |
| **`safety`** | `safe_util_limit: 0.85`, `safety_headroom: 1.25`, `balance_factor: 1.3` | `SafeFilter` maksimum hat doluluk eşiği ve ECMP dengesizlik güvenlik payı |
| **`agents`** | `gamma: 0.98`, `learning_rate: 0.0003`, PPO (`n_steps: 256`, `batch_size: 64`, `ent_coef: 0.02`, `net_arch: [128, 128]`), DQN (`buffer_size: 10000`, `net_arch: [128, 128]`) | Stable-Baselines3 PPO ve DQN hiperparametreleri |
| **`splits`** | `train_ratio: 0.7`, `val_ratio: 0.15`, `embargo_steps: 4`, `seed_ranges: {train: [0, 50000], val: [60000, 70000], test: [70000, 80000]}` | Kronolojik zaman serisi bölmesi, sınırlar arası 4 adımlık sızıntı tamponu ve kesişimsiz tohum aralıkları |

---

## 6. Ekip İçi Geliştirme, Eğitim ve Test Rehberi

### A. Sık Kullanılan Geliştirici Komutları

```powershell
# 1. Tam Regresyon Test Paketi (255 birim, entegrasyon, eşzamanlılık ve güvenlik testi)
python -B -m pytest tests/ -q -p no:cacheprovider

# 2. REV-08 Tekrarlanabilir Deney Matrisi (Varsayılan güvenli Dry-Run plan doğrulaması)
python -B scripts/run_rev08_experiments.py

# 3. REV-08 Hızlı CPU Smoke Testi (Sınırlandırılmış eğitim + validasyon aday seçimi)
python -B scripts/run_rev08_experiments.py --smoke

# 4. Fat-Tree k=4 Kontrollü Pilot Eğitimi (2048 adımlık hızlı doğrulama)
python -B scripts/train_pilot_fattree_k4.py --smoke-test

# 5. Sızıntısız Hybrid DC Eğitim & Doğrulanmış REV-05 Paket Üretimi (Python API)
python -B -c "from src.agents.hybrid_dc_pipeline import run_hybrid_dc_smoke; print(run_hybrid_dc_smoke())"

# 6. 300-DPI Yayın Grafiklerini Yeniden Üretme (results/figures/*.png)
python -B scripts/generate_final_figures.py
```

> **CI / Otomatik Doğrulama:** `.github/workflows/ci.yml` iş akışı `main`, `RL-2` ve `RL_v3` dallarına yapılan her `push` ve `pull_request` işleminde Ubuntu üzerinde Python 3.12 ile `255` testlik tam regresyon paketini otomatik koşturur.

---

### B. Proje Dizin Yapısı

```text
GreenNet-RL/
├── .github/workflows/ci.yml           # GitHub Actions otomatik Python 3.12 pytest CI hattı
├── config.json                        # Merkezi güç, ortam, ödül, karbon, SafeFilter, RL ve split ayarları
├── Dockerfile                         # Taşınabilir python:3.12-slim üretim kapsayıcı tanımı
├── docker-compose.yml                 # Tek komutluk Docker Compose servisi (8000:8000)
├── run.py                             # Canlı simülatör ve FastAPI telemetri sunucusu giriş noktası
├── requirements.txt                   # Python bağımlılıkları (Gymnasium, SB3, PyTorch, FastAPI, NetworkX)
├── README.md                          # Jüri tanıtım ve ekip operasyon el kitabı
├── ARCHITECTURE.md                    # Katmanlı modüler yazılım, SDN ve SEC-02 güvenlik mimarisi
├── REVISION_LOG.md                    # Kronolojik mühendislik kararları ve revizyon günlüğü
├── src/
│   ├── config.py                      # mtime-duyarlı merkezi config.json yükleyici
│   ├── metrics.py                     # Birleşik enerji (kWh), karbon (kg CO₂) ve ağırlıklı QoS motoru
│   ├── data/
│   │   └── dc_traffic_loader.py       # DCTCP/VL2/FB_Hadoop CDF, Alibaba izi ve embargo split yükleyici
│   ├── network/
│   │   ├── topology.py                # FatTree (k=4, k=6), NSFNET ve merkezi TopologyFactory
│   │   ├── traffic.py                 # Sentetik ve hybrid_dc trafik/yerellik (LocalityConfig) üreticisi
│   │   └── power_model.py             # 140W/8W şasi, 350J uyanma, IEEE 802.3az EEE/LPI ve karbon modeli
│   ├── env/
│   │   ├── green_network_env.py       # Gymnasium MDP ortamı ve nedensel SafeFilter döngüsü
│   │   ├── routing_engine.py          # FlowRoutingEngine (durumsuz ECMP yönlendirme ve kuyruk gecikmesi)
│   │   └── reward_engine.py           # GreenRewardEngine (çok amaçlı ödül + opsiyonel karbon çarpanı)
│   ├── agents/
│   │   ├── checkpoint_bundle.py       # REV-05 SHA-256 atomik model paketi doğrulama ve yükseltme
│   │   ├── rl_agent.py                # GreenRLAgent (PPO/DQN, GreenDCNFeaturesExtractor, provenance)
│   │   ├── hybrid_dc_pipeline.py      # Sızıntısız hybrid_dc eğitim, val seçimi ve unseen test hattı
│   │   ├── safety.py                  # SafeAgent ve gözlem tabanlı TelemetrySafetyFilter
│   │   ├── baselines.py               # OSPFBaselineAgent, StaticHeuristicAgent, ThresholdLoadAgent
│   │   ├── live_trainer.py            # Canlı eğitim yöneticisi ve LiveHeadToHeadArena
│   │   └── evaluate.py                # İstatistiksel ortalama, standart sapma ve güven aralığı araçları
│   ├── sdn/
│   │   ├── policy_bridge.py           # Doğrulanmış RL paketlerinden saf Python OpenFlow 1.3 plan üretici
│   │   ├── controller.py              # Ryu SDN denetleyici entegrasyonu
│   │   └── mininet_exporter.py        # Mininet topoloji betiği dışa aktarıcısı
│   └── web/
│       ├── server.py                  # SEC-02 lifespan, kilit hiyerarşisi ve geri-alma korumalı FastAPI
│       └── static/                    # Canlı görselleştirme arayüzü (index.html, app.js, styles.css)
├── scripts/
│   ├── run_rev08_experiments.py       # REV-08 çoklu-tohum tekrarlanabilir deney ve ablasyon betiği
│   ├── generate_final_figures.py      # 300-DPI yayın kalitesinde Matplotlib grafik üreticisi
│   ├── train_pilot_fattree_k4.py      # Fat-Tree k=4 kontrollü pilot eğitim betiği
│   ├── benchmark.py                   # Standart topoloji karşılaştırma betiği
│   └── benchmark_k6.py                # Fat-Tree k=6 ölçekleme benchmark betiği
├── models/                            # Yükseltilmiş REV-05 SHA-256 PPO/DQN paketleri ve metadata JSON'ları
├── results/
│   ├── figures/                       # 300-DPI yayın grafikleri (PNG)
│   ├── final_hybrid_dc_benchmark.json # 240 adımlık unseen hybrid_dc test-split resmi sonuçları
│   └── rev08_multiseed_summary.json   # 5 tohumlu (15 bölüm/politika) REV-08 istatistiksel özeti
└── tests/                             # 255 otomatik test (RL, paket, trafik, karbon, SDN, web güvenliği)
```

---

### C. İlgili Teknik Dokümanlar ve Tarihsel Arşiv Notu

- **[ARCHITECTURE.md](ARCHITECTURE.md):** Katmanlı yazılım mimarisi, `FlowRoutingEngine` / `GreenRewardEngine` ayrımı, `PolicyBridge` ve `SEC-02` FastAPI kilit sıralaması.
- **[REVISION_LOG.md](REVISION_LOG.md):** Projenin tüm mühendislik revizyonları (`REV-01`..`REV-08`, Paket B1/B2, kök neden analizleri ve doğrulama kayıtları).
- **[results/EXPERIMENT_REPORT.md](results/EXPERIMENT_REPORT.md)** ve **[results/ABLATION_REPORT.md](results/ABLATION_REPORT.md):** Önceki pilot fazlara ve ödül/güvenlik ablasyon incelemelerine ait araştırma raporları.

> **Tarihsel Arşiv Notu (`mininet_scripts/` ve Eski Abilene Dosyaları):** Depo kökündeki `mininet_scripts/` klasörü ile `scripts/` ve `results/` altındaki erken aşama SNDlib Abilene WAN deney çıktıları (`*abilene*`) bilimsel izlenebilirlik amacıyla **salt tarihsel arşiv** olarak korunmaktadır. Güncel aktif çalışma zamanı, web arenası ve 255 testlik doğrulama paketi tamamen sızıntısız **`hybrid_dc`** veri merkezi trafiği ile **`fattree_k4`**, **`fattree_k6`** ve **`nsfnet`** topolojileri üzerinde çalışmaktadır (`BLOCKER-4` kapalı).

---

## 7. Bilimsel Sınırlar ve Lisans

- **Analitik Güç ve Karbon Modeli:** Raporlanan tüm güç (`W`), enerji (`kWh`), geçiş enerjisi (`350 J` şasi uyanma, `2 J` port uyanma) ve karbon (`420 gCO₂/kWh`) metrikleri IEEE 802.3az EEE/LPI ve hızlı bekleme donanım literatürüne dayalı analitik simülasyon çıktılarıdır; fiziksel anahtar donanımı üzerinde wattmetre ile ölçülmemiştir.
- **Veri ve Atıf:** Ampirik akış boyutu dağılımları yayımlanmış veri merkezi trafik literatürüne (*Alizadeh et al., DCTCP*; *Greenberg et al., VL2*; *Roy et al., Inside the Social Network's Datacenter Network*) ve Alibaba küme iş yükü zarf istatistiklerine dayanmaktadır.
- **Lisans:** Bu proje akademik araştırma ve eğitim amaçlı açık kaynak olarak **MIT Lisansı** kapsamında sunulmaktadır.
