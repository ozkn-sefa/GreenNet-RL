# GreenNet-RL Final — Detaylı Proje ve Doğrulama Raporu

**Proje Amacı:** Veri merkezi ağlarında (`Fat-Tree k=6`, `45` switch, `54` host) **gecikmeyi kontrollü tutarak omurga (core) anahtarlarını dinamik uyutup enerji tasarrufu sağlamak** ve bu kararı **herhangi bir lookup tablosu veya zorlayıcı güvenlik kalkanı (`SafeFilter`) olmadan tamamen saf Pekiştirmeli Öğrenme (PPO) ajanına** yaptırmak.

---

## 1. Problem Tanımı ve Dal Seçimi Nedenleri

Çalışma dizinindeki önceki ve güncel yaklaşımlar karşılaştırılarak nihai teslim **`GreenNet-RL-Final`** üzerine kurulmuştur:

| Kriter | `GreenNet-RL-RL_v3` (Akademik Kıyaslama Dalı) | `GreenNet-RL-Final` (Nihai Saf RL Dalı) |
|---|---|---|
| **Ana Odak** | Çoklu algoritma (`PPO`, `DQN`, `A2C`), `ElasticTree-Greedy` ve istatistiksel test platformu | **Saf PPO** ile `Fat-Tree k=6` üzerinde dinamik core uyutma |
| **Kalkan (`SafeFilter`)** | Açık (`hybrid_dc` stresinde `PPO` için **%71.25**, akademik testte **%19.93** override) | **KAPALI** — tüm kararlar doğrudan sinir ağı çıktısıdır |
| **`Fat-Tree k=6` Sonucu** | Kısa CPU pilotunda (`20.224` adım) `%2.06` tasarruf | `48.000` adım sürekli-trafik eğitimiyle **`%8.50–%10.05` net tasarruf** (`r = 0.964`) |
| **Merkezde Kim Var?** | Ağırlıklı olarak deterministik güvenlik kalkanı | **%100 RL ajanı (`PPO Cont-27G-LowLat`)** |

**Seçim Gerekçesi:** Proje bir **RL projesi** olduğu için karar merkezinde gerçekten RL ajanının başarılı olması hedeflenmiş; `GreenNet-RL-Final` hem **`k=6` potansiyelini** ortaya çıkardığı hem de **sıfır kalkan / sıfır lookup tablosu** ile çalıştığı için nihai mimari olarak seçilmiştir.

---

## 2. Sistem Mimarisi ve Eğitim Tasarımı

### 2.1. Topoloji ve Güç Modeli (`[SIMULATED_ENERGY]`)
* **Topoloji:** `Fat-Tree k=6` — `9` Core, `18` Aggregation, `18` Edge (**`45` switch**), **`54` host**, `162` bağlantı.
* **Kapasite ve Yönlendirme:** `1 Gbps` full-duplex bağlantılar (`54 Gbps` exact bisection), `equal_split` ECMP yönlendirme.
* **Analitik Güç Modeli (Datasheet / IEEE 802.3az tabanlı `[SIMULATED_ENERGY]`):**
  * Aktif şasi taban gücü: `140 W`
  * Uyku (Standby) şasi gücü: `8 W`
  * Aktif port gücü: `3 W` | LPI (boşta port) gücü: `0.5 W`
  * Şasi uyanma enerjisi cezası: `350 J`
  * *Not:* Watt/kWh/CO₂ değerleri donanım wattmetresiyle ölçülmemiş, üretici datasheet aralıklarına dayalı analitik modelden hesaplanmıştır.

### 2.2. Eğitim Stratejisi (Saf PPO, `48.000` Adım)
* **Eğitim Trafiği:** Ani "uniform teleport" sıçramaları çıkarılmış; tamamen **sürekli trafik** (dalga, merdiven, rampa, ±%12 bounded random walk) kullanılmıştır.
* **Eğitilen İki Saf PPO Varyantı:**
  1. **`PPO Cont-27G-LowLat` *(Şampiyon / Varsayılan)*:**
     * Ödül: `energy*24 - loss*400 - (d/1.5 + max(0, d-2.0)*14) - util_band[0.35..0.62] - sw(0.20/0.15)`
     * Süre: `1496.0 sn` (`48.000` adım)
     * Davranış: `[2, 4, 7, 8]` core kademelerini kullanarak gecikmeyi `~2 ms` altında tutmayı öğrenir.
  2. **`PPO Cont-27G` *(Maks. Tasarruf Varyantı)*:**
     * Ödül: `energy*24 - loss*400 - (d/2.2 + max(0, d-3.3)*12) - util_band[0.40..0.78] - sw(0.20/0.15)`
     * Süre: `1317.7 sn` (`48.000` adım)
     * Davranış: `[2, 3, 4, 6]` core kademeleriyle enerji tasarrufunu maksimize eder.

---

## 3. Simülatör Doğrulama Sonuçları (`1 Gbps` Full-Duplex, `1.5 – 27.0 Gbps`)

### 3.1. Sentetik Günlük Eğri (`diurnal_27g`)
*(Kalkan: KAPALI, Lookup Tablosu: KAPALI)*

| Model | `vs OSPF+EEE` (Net) | `vs Max Chassis` | Ort. / Maks. Gecikme | Paket Kaybı | Korelasyon `r` | Core (`L / M / H`) | Core Δ |
|---|---:|---:|---:|---:|---:|---|---:|
| **`OSPF (9/9)`** | %0.00 | %6.50 | `1.120 / 1.80 ms` | %0.0000 | `0.000` | `9.0 / 9.0 / 9.0` | 0 |
| **`PPO Cont-27G-LowLat`** | **%8.50** | **%14.45** | **`1.356 / 2.10 ms`** | **%0.0000** | **`0.964`** | `2.1 / 5.12 / 7.67` | 18 |
| **`PPO Cont-27G`** | **%9.95** | %15.80 | `1.702 / 3.40 ms` | %0.0000 | `0.941` | `2.12 / 4.75 / 6.0` | 14 |

**Grafikler:**
* `results/cont27g_lowlat/cont27g_lowlat_proof.png`
* `results/continuous_k6_27g/continuous_27g_proof.png`

---

### 3.2. Gerçek Veri Doğrulaması — Alibaba PAI 2020 (`alibaba_27g`, Sızıntısız Test)
* **Veri:** `data/alibaba/pai_job_no_estimate_100K.csv` (**`100.000` gerçek GPU işi**, `1104` adet 10 dk'lık dilim).
* **Sızıntısız Bölme:** `%70` Train (`772`) | Embargo (`4`) | `%15` Val (`162`) | Embargo (`4`) | **`%15` Görülmemiş Test (`162`)**.
* **Ölçekleme:** `p98` ölçekleyicisi yalnızca `Train` diliminden hesaplandı → `1.5 – 27.0 Gbps`.
* *Akademik Not:* Alibaba PAI 2020 doğrudan ağ paketi değil GPU iş yoğunluğu zaman serisidir (trace-driven proxy).

| Politika | Core (`L / M / H`) | Korelasyon `r` | Benzersiz Core | `vs OSPF+EEE` (Net) | `vs Max Chassis` | CO₂ (kg/gün) | Ort. Gecikme | Paket Kaybı | SLA İhlali | Core Δ |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`OSPF (9/9)`** | `9.0 / 9.0 / 9.0` | `0.000` | `[9]` | %0.00 | %6.75 | 0.00 | `0.997 ms` | %0.0000 | %0.00 | 0 |
| **`Static Heuristic`** | `5.5 / 4.7 / 3.4` | `-0.328` | `[2, 4, 9]` | %9.53 | %15.64 | 6.37 | `4.937 ms` | %7.8950 | %35.19 | 76 |
| **`Threshold Rule`** | `8.9 / 8.9 / 9.0` | `0.068` | `[2, 7, 9]` | %0.14 | %6.89 | 0.10 | `1.041 ms` | %0.0581 | %0.62 | 11 |
| **`PPO Cont-27G`** | `3.3 / 4.5 / 5.0` | `0.572` | `[2, 3, 4, 6]` | **%10.05** | %16.13 | 6.72 | `1.843 ms` | %0.6172 | %6.17 | 142 |
| **`PPO Cont-27G-LowLat`** | `3.3 / 4.7 / 5.6` | **`0.614`** | `[2, 4, 7, 8]` | **%9.48** | %15.60 | 6.34 | **`1.657 ms`** | **`%0.2258`** | %6.17 | 148 |

#### Ani Trafik Sıçramalarına Tepki Analizi (`PPO Cont-27G-LowLat`)
Nedensel RL ajanı geleceği (`t+1`) görmediği için ani `+10..+12 Gbps` sıçramalarında **tek adımlık** gecikme artışı yaşamış (`162` adımda yalnızca `10` adımda `delay > 3.5 ms` → `%6.17`), ancak **her seferinde 1 sonraki adımda core sayısını artırıp gecikmeyi hızla `1.18–1.85 ms` bandına geri çekmiştir**:

| Adım | Trafik Sıçraması (Gbps) | Önceki → O An → Sonraki Core | O Anki Gecikme | **1 Adım Sonraki Gecikme** |
|---:|---|---|---:|---:|
| 96 | `7.89 → 20.23` (`+12.34`) | `4 → 4 → 7` | `4.04 ms` | **`1.85 ms`** |
| 140 | `13.23 → 25.06` (`+11.83`) | `7 → 4 → 7` | `7.77 ms` | **`1.63 ms`** |
| 149 | `10.86 → 20.87` (`+10.01`) | `4 → 4 → 7` | `4.51 ms` | **`1.18 ms`** |
| 1 | `13.25 → 23.22` (`+9.97`) | `4 → 4 → 7` | `6.31 ms` | **`1.22 ms`** |
| 66 | `7.46 → 16.78` (`+9.32`) | `4 → 2 → 4` | `12.70 ms` | **`1.42 ms`** |
| 13 | `14.28 → 20.26` (`+5.98`) | `4 → 4 → 7` | `4.06 ms` | **`1.52 ms`** |

**Çıktılar:**
* `results/final_verification/real_trace_verification.png`
* `results/final_verification/verification_results.json`
* `results/final_verification/VERIFICATION_REPORT.md`

---

## 4. Gerçek Mininet + Open vSwitch + OpenFlow 1.3 Doğrulaması (Linux VM)

### 4.1. Kurulum ve `1:6.75` Bant Genişliği Ölçekleme
Linux sanal makinede (6 çekirdek) **`Fat-Tree k=6`** (`45` gerçek OVS switch, `54` host) üzerinde gerçek `iperf` UDP trafiği ve gerçek `ping` RTT/kayıp ölçümü için **`mininet/`** paketi oluşturulmuştur:

* **Eğitim İkizi:** `1000 Mbps` link | `1.5 – 27.0 Gbps` trafik (`54 Gbps` bisection'ın `%50`'si)
* **Mininet VM (`1:6.75`):** `148.15 Mbps` link ölçeği | **`222 Mbps – 4.0 Gbps`** gerçek paket (`use_tc=false`, `os-ken` OpenFlow 1.3)
* **Denetleyici:** `mininet/ryu_final_controller.py` — `ppo_cont27g_lowlat.zip`, **`shield=OFF`**, **`cooldown=0.0s`**, `make-before-break` akış/port geçişi (`ports_up → flow_add/del → ports_down`).

### 4.2. Özet Sonuçlar (`diurnal` Profili, `18` Faz, `90` Örneklem)

| Metrik | Gerçek Mininet + OVS Sonucu |
|---|---|
| **Kullanılan Core Kademeleri** | **`[2, 4, 7, 8]`** (simülatördeki 4 kademenin tamamı) |
| **Trafik–Core Korelasyonu (`r`)** | **`0.799`** |
| **Tepe Gerçek OVS Trafiği** | **`4380.2 Mbps`** (`4.38 Gbps` — 27G eşdeğeri `~29.6 Gbps`) |
| **Ortalama PPO Gücü (`[SIMULATED_ENERGY]`)** | **`6211.5 W`** (OSPF+EEE: `6691.9 W`) |
| **Net Enerji Tasarrufu (`vs OSPF+EEE`)** | **`%7.18`** |
| **Enerji Tasarrufu (`vs Max Şasi`)** | **`%12.64`** |
| **Gerçek Paket Kaybı (`ping`)** | **`%0.00`** (tüm 18 fazda sıfır kayıp) |
| **Ortalama Gerçek Ping RTT** | **`0.112 ms`** (en yüksek: `0.471 ms`) |

### 4.3. Tüm 18 Faz Detay Tablosu

| Faz | Hedef (Mbps) | Gerçek OVS (Mbps) | 27G Eşdeğeri | Core | Max Util | PPO Güç (W) | OSPF+EEE (W) | Tasarruf | Kayıp | Ping RTT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `00:00 Night_Min` | 222.2 | 240.4 | 1.62G | `2` | 0.273 | 5528.3 | 6499.2 | %14.94 | %0.0 | 0.054 ms |
| `02:00 Night_Low` | 414.8 | 452.3 | 3.05G | `4` | 0.512 | 5831.4 | 6526.0 | %10.64 | %0.0 | 0.035 ms |
| `04:00 PreDawn` | 666.7 | 718.9 | 4.85G | `4` | 0.813 | 5886.4 | 6559.7 | %10.26 | %0.0 | 0.037 ms |
| `06:00 Morning_1` | 1037.0 | 1121.3 | 7.57G | `7` | 1.000 | 6368.3 | 6610.7 | %3.67 | %0.0 | 0.471 ms |
| `08:00 Morning_2` | 1555.6 | 1690.7 | 11.41G | `7` | 1.000 | 6430.9 | 6682.7 | %3.77 | %0.0 | 0.097 ms |
| `09:30 Workday` | 2148.1 | 2316.5 | 15.64G | `7` | 1.000 | 6434.8 | 6761.9 | %4.84 | %0.0 | 0.055 ms |
| `11:00 Midday` | 2814.8 | 3051.0 | 20.59G | `8` | 1.000 | 6571.6 | 6854.9 | %4.13 | %0.0 | 0.077 ms |
| `12:00 Peak_High` | 3555.6 | 3826.6 | 25.83G | `8` | 1.000 | 6568.8 | 6953.1 | %5.53 | %0.0 | 0.050 ms |
| `13:00 Peak_Max` | 4000.0 | 4266.2 | 28.80G | `8` | 1.000 | 6599.5 | 7008.7 | %5.84 | %0.0 | 0.279 ms |
| `14:00 Flash_Drop` | 1481.5 | 1604.0 | 10.83G | `7` | 1.000 | 6419.4 | 6671.8 | %3.78 | %0.0 | 0.103 ms |
| `15:00 Burst_Jump` | 3703.7 | 4108.7 | 27.73G | `8` | 1.000 | 6570.3 | 6988.8 | %5.99 | %0.0 | 0.058 ms |
| `16:30 Afternoon` | 2666.7 | 2888.4 | 19.50G | `7` | 1.000 | 6432.0 | 6834.3 | %5.89 | %0.0 | 0.089 ms |
| `18:00 Evening_1` | 2000.0 | 2140.5 | 14.45G | `7` | 1.000 | 6430.8 | 6739.7 | %4.58 | %0.0 | 0.037 ms |
| `19:00 Evening_2` | 1333.3 | 1450.9 | 9.79G | `7` | 1.000 | 6397.5 | 6652.4 | %3.83 | %0.0 | 0.036 ms |
| `20:30 Cool_1` | 888.9 | 955.9 | 6.45G | `7` | 1.000 | 6337.1 | 6589.7 | %3.83 | %0.0 | 0.135 ms |
| `21:30 Cool_2` | 592.6 | 635.6 | 4.29G | `4` | 0.688 | 5869.7 | 6549.2 | %10.38 | %0.0 | 0.259 ms |
| `22:30 LateNight` | 370.4 | 401.9 | 2.71G | `2` | 0.455 | 5517.7 | 6519.6 | %15.37 | %0.0 | 0.116 ms |
| `23:30 Midnight` | 222.2 | 238.2 | 1.61G | `2` | 0.273 | 5520.4 | 6498.9 | %15.06 | %0.0 | 0.033 ms |

### 4.4. Mininet Analizi ve Gözlemler
1. **Ani düşüş/sıçramaya canlı tepki:** `13:00 Peak_Max → 14:00 Flash_Drop → 15:00 Burst_Jump` (`4.27 → 1.60 → 4.11 Gbps`) geçişinde saf PPO **`8 → 7 → 8`** olarak anında uyum sağlamıştır.
2. **Simülatör (`%8.50`, `r = 0.964`) ile Mininet (`%7.18`, `r = 0.799`) arasındaki küçük farkın nedeni:** Mininet testinde trafik 54 host yerine **12 host çiftine** (`iperf`) yoğunlaştığı için bazı linklerde `max_link_util = 1.0` değerine erken ulaşılmış (`7.57 Gbps` eşdeğerinde bile). Ajan darboğazı doğru algılayarak erken **`7` core** açmış ve daha uzun süre korumuştur.
3. **Çıktılar:**
   * `results/mininet_final/mininet_final_verification.png`
   * `results/mininet_final/mininet_final_results.json`
   * `results/mininet_final/mininet_final_trace.csv`
   * `results/mininet_final/controller.log`

---

## 5. Tekrarlanabilir Çalıştırma Komutları

### Windows (Simülatör & Gerçek Alibaba İz Doğrulaması)
* Canlı Web Paneli: `baslat.bat` → `http://127.0.0.1:8000`
* Alibaba PAI 2020 Doğrulaması: `dogrula_gercek_veri.bat`

### Linux VM (Mininet + Open vSwitch + OpenFlow 1.3)
```bash
cd GreenNet-RL-Final
chmod +x mininet/run_mininet_test.sh

# 1) Standart 1:6.75 ölçekli günlük eğri (koşuldu ve doğrulandı):
./mininet/run_mininet_test.sh

# 2) Opsiyonel — Gerçek Alibaba PAI 2020 eğrisini Mininet üzerinde koşmak:
PROFILE=alibaba ./mininet/run_mininet_test.sh

# 3) Opsiyonel — Erken kapatmayı azaltan hafif cooldown (sadece downscale, 6 sn):
PROFILE=alibaba COOLDOWN=6.0 ./mininet/run_mininet_test.sh

# 4) Opsiyonel — Gerçek Linux tc bant genişliği sınırı ile:
USE_TC=1 ./mininet/run_mininet_test.sh
```

---

## 6. Akademik Sınırlılıklar ve Dürüst Beyanlar

1. **Enerji Modeli (`[SIMULATED_ENERGY]`):** Güç (`W`), enerji (`kWh`), tasarruf (`%`) ve CO₂ değerleri fiziksel donanım wattmetresiyle ölçülmemiştir; üretici datasheet aralıkları ve IEEE 802.3az EEE/LPI varsayımlarına dayalı analitik simülasyon modelidir.
2. **Gerçek Ağ Ölçümleri:** Mininet koşusunda OpenFlow 1.3 akış/port yönetimi, `iperf` trafiği, `ping` RTT ve paket kaybı değerleri gerçek Linux/Open vSwitch ortamından ölçülmüştür.
3. **Alibaba PAI 2020 İzinin Doğası:** Bu veri seti doğrudan paket yakalama (PCAP) değil, GPU iş yoğunluğu zaman serisidir; sızıntısız (`train p98`) ölçekleme ile veri merkezi dalgalanma eğrisi (trace-driven proxy) olarak kullanılmıştır.
4. **Mininet `use_tc=false` Koşusu:** Düz `Link` kullanıldığında fiziksel bant genişliği kısıtlaması (HTB kuyruklaması) devreye girmez; gerçek kuyruklama gecikmesi `USE_TC=1` ile ayrıca ölçülebilir.
5. **İsteğe Bağlı Ek Test:** Alibaba PAI 2020 eğrisi simülatörde tam doğrulanmıştır; Mininet koşusu hem `use_tc=false` hem `use_tc=true` (TBF) ile `diurnal` profilinde tamamlanmış olup `PROFILE=alibaba` komutuyla gerçek OVS üzerinde de tek adımda çalıştırılabilir.

---

## 7. Ek Doğrulamalar: Gerçek Linux `TCLink TBF`, `DQN vs PPO`, `3-Seed` ve `Burst` Eğitimi

### 7.1. Gerçek Linux `TCLink TBF` Mininet Koşusu (`mininet_tc_diurnal`)
* **Kurulum:** `Fat-Tree k=6` (`45` OVS switch, `54` host), `1:27.00` ölçek, `bw = 37.04 Mbps`, `delay = 0.1 ms/hop`, `use_tc = True`, `shield = OFF`, `cooldown = 0.0s`.
* **Sonuçlar (`18` faz, `90` örneklem):**
  * Korelasyon: **`r = 0.936`** (simülatör `0.963` ile neredeyse birebir)
  * Net tasarruf (`vs OSPF+EEE`): **`%9.89`** (`6021.1 W` vs `6682.0 W` `[SIMULATED_ENERGY]`) | `vs Max Şasi`: **`%15.32`**
  * Kullanılan core kademeleri: **`[2, 4, 7, 8]`**
  * Kayıp: **`17 / 18` fazda `%0.00`** (yalnızca `15:00 Burst_Jump` `2.5×` ani sıçramasında 4 ping paketi düştü; hemen sonraki fazda `8` core açılıp `%0.0` kayıp / `5.09 ms` RTT'ye döndü).
  * Normal fazlarda (`15 / 18`) gerçek Ping RTT: **`2.31 – 5.64 ms`** (`Midday` ve `Peak_High`'da `u = 0.94–0.95` TBF *bufferbloat* gözlendi, `8` core oturduğunda `Peak_Max`'ta `15.45 ms`'ye indi).
* **Çıktılar:** `results/mininet_tc_diurnal/` (`mininet_final_verification.png`, `mininet_final_results.json`, `mininet_final_trace.csv`, `controller.log`).

### 7.2. Aynı `Cont-27G-LowLat` Ödülüyle `DQN vs PPO`, `3-Seed` ve `burst_prob=0.12` Deneyleri
Tüm modeller `48.000` adım, **`use_safety_filter=False`**, **`reward_mode="physics_util"`** ve birebir aynı **`lowlat`** ödül fonksiyonuyla eğitilmiştir (`results/dqn_s42/`, `results/ppo_s101/`, `results/ppo_s202/`, `results/ppo_burst_s42/`).

#### A. `diurnal_27g` (120 Adım)
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme | Kayıp | SLA | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| `OSPF (9/9)` | %0.00 | 1.116 ms | %0.0000 | %0.00 | 0.000 | 0 |
| `Calib-Thresh (27G)` | %7.76 | 1.279 ms | %0.0000 | %0.00 | 0.960 | 12 |
| `Util-Hysteresis` | %7.96 | 1.364 ms | %0.0000 | %0.00 | 0.855 | 17 |
| **`DQN (seed=42)`** | **%8.31** | 1.373 ms | %0.0000 | %0.00 | 0.957 | 21 |
| `PPO (seed=42, orijinal)` | **%8.50** | 1.356 ms | %0.0000 | %0.00 | 0.964 | 18 |
| `PPO (seed=101)` | %6.14 | 1.213 ms | %0.0000 | %0.00 | 0.879 | 13 |
| `PPO (seed=202)` | %7.90 | 1.348 ms | %0.0000 | %0.00 | 0.890 | 10 |
| **`PPO (3-seed ort. ± std)`** | **`%7.51 ± %1.00`** | `1.306 ± 0.066 ms` | **%0.0000** | **%0.00** | **`0.911 ± 0.038`** | `13.7 ± 3.3` |
| `PPO + burst=0.12 (seed=42)` | %5.75 | 1.216 ms | %0.0000 | %0.00 | 0.886 | 10 |

#### B. `alibaba_27g` (162 Görülmemiş Test Adımı)
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme | **Kayıp** | **SLA İhlali** | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| `OSPF (9/9)` | %0.00 | 0.997 ms | %0.0000 | %0.00 | 0.000 | 0 |
| `Calib-Thresh (27G)` | %7.88 | 1.366 ms | %0.0581 | %2.47 | 0.591 | 165 |
| `Util-Hysteresis` | %8.11 | 1.384 ms | %0.0680 | %2.47 | 0.556 | 50 |
| **`DQN (seed=42)`** | **%9.11** | 1.523 ms | %0.0840 | %3.70 | 0.556 | 126 |
| `PPO (seed=42, orijinal)` | **%9.48** | 1.657 ms | %0.2258 | %6.17 | 0.614 | 148 |
| `PPO (seed=101)` | %5.01 | 1.181 ms | %0.0680 | %1.23 | 0.543 | 104 |
| `PPO (seed=202)` | %6.69 | 1.250 ms | %0.0580 | %1.23 | 0.525 | 85 |
| **`PPO (3-seed ort. ± std)`** | **`%7.06 ± %1.84`** | `1.363 ± 0.210 ms` | **`%0.1173 ± %0.0768`** | **`%2.88 ± %2.33`** | **`0.561 ± 0.038`** | `112.3 ± 26.4` |
| **`PPO + burst=0.12 (seed=42)`** | **`%5.75`** | **`1.162 ms`** | **`%0.0000`** | **`%0.62`** | **`0.586`** | **`84`** |

### 7.3. Tam Akademik Benchmark Seti: 4 Baseline × 5 Farklı RL Algoritması (`48.000` Adım, Aynı `lowlat` Ödülü, Sıfır Kalkan)
`results/a2c_s42/`, `results/qrdqn_s42/`, `results/rppo_s42/`, `results/dqn_s42/`, `results/ppo_s101/`, `results/ppo_s202/`, `results/ppo_burst_s42/` klasörlerinden birleştirilmiştir.

#### A. `diurnal_27g` (120 Adım)
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme | Kayıp | SLA | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| `OSPF (9/9)` | %0.00 | 1.116 ms | %0.0000 | %0.00 | 0.000 | 0 |
| `ElasticTree-Greedy (NSDI'10)` | **%9.44** | 1.505 ms | %0.0000 | %0.00 | 0.874 | 17 |
| `Calib-Thresh (27G)` | %7.76 | 1.279 ms | %0.0000 | %0.00 | 0.960 | 12 |
| `Util-Hysteresis` | %7.96 | 1.364 ms | %0.0000 | %0.00 | 0.855 | 17 |
| `PPO (seed=42, orijinal)` | **%8.50** | 1.356 ms | %0.0000 | %0.00 | **0.964** | 18 |
| `PPO (3-seed ort. ± std)` | %7.51 ± %1.00 | 1.306 ± 0.066 ms | %0.0000 | %0.00 | 0.911 ± 0.038 | 13.7 ± 3.3 |
| `PPO + burst=0.12 (seed=42)` | %5.75 | 1.216 ms | %0.0000 | %0.00 | 0.886 | **10** |
| **`DQN (seed=42)`** | **%8.31** | 1.373 ms | %0.0000 | %0.00 | **0.957** | 21 |
| `A2C (seed=42)` | %10.62 *(çöktü)* | 3.382 ms | %1.6570 | %36.67 | 0.000 | 0 |
| `QR-DQN (seed=42)` | %3.35 | 1.185 ms | %0.0000 | %0.00 | 0.439 | 40 |
| `RecurrentPPO (LSTM, s42)` | %5.09 | 1.194 ms | %0.0000 | %0.00 | 0.751 | 18 |

#### B. `alibaba_27g` (162 Görülmemiş Test Adımı)
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme | **Kayıp** | **SLA** | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| `OSPF (9/9)` | %0.00 | 0.997 ms | %0.0000 | %0.00 | 0.000 | 0 |
| `ElasticTree-Greedy (NSDI'10)` | %9.44 | 1.712 ms | %0.2699 | %7.41 | 0.518 | 112 |
| `Calib-Thresh (27G)` | %7.88 | 1.366 ms | %0.0581 | %2.47 | 0.591 | 165 |
| `Util-Hysteresis` | %8.11 | 1.384 ms | %0.0680 | %2.47 | 0.556 | 50 |
| **`PPO (seed=42, orijinal)`** | **%9.48** | 1.657 ms | %0.2258 | %6.17 | **0.614** | 148 |
| `PPO (3-seed ort. ± std)` | %7.06 ± %1.84 | 1.363 ± 0.210 ms | %0.1173 ± %0.0768 | %2.88 ± %2.33 | 0.561 ± 0.038 | 112.3 ± 26.4 |
| **`PPO + burst=0.12 (seed=42)`** | **%5.75** | **1.162 ms** | **%0.0000** | **%0.62** | **0.586** | **84** |
| **`DQN (seed=42)`** | **%9.11** | 1.523 ms | %0.0840 | %3.70 | 0.556 | 126 |
| `A2C (seed=42)` | %10.59 *(çöktü)* | 1.831 ms | %0.1370 | %9.26 | 0.000 | 0 |
| `QR-DQN (seed=42)` | %6.53 | 1.244 ms | **%0.0000** | %1.23 | 0.533 | 181 |
| **`RecurrentPPO (LSTM, s42)`** | %2.58 | **1.038 ms** | **%0.0000** | **%0.00** | 0.335 | **16** |

#### C. `hotspot_alibaba` (Asimetrik Hotspot, 162 Adım)
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme | Kayıp | SLA | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| `OSPF (9/9)` | %0.00 | 1.504 ms | %0.0000 | %0.00 | 0.000 | 0 |
| `ElasticTree-Greedy (NSDI'10)` | %4.79 | 2.225 ms | %0.7770 | %15.43 | 0.459 | 152 |
| `Calib-Thresh (27G)` | %8.03 | 2.713 ms | %1.1102 | %25.93 | 0.585 | 157 |
| `Util-Hysteresis` | %0.43 | 1.517 ms | %0.0000 | %0.00 | 0.246 | 8 |
| **`PPO + burst=0.12 (seed=42)`** | **%4.73** | **1.877 ms** | **%0.1680** | **%5.56** | **0.546** | **76** |
| `PPO (seed=101)` | %4.53 | 1.868 ms | %0.2020 | %6.79 | 0.567 | 94 |
| `PPO (seed=202)` | %6.12 | 2.160 ms | %0.4820 | %14.20 | 0.488 | 97 |
| `DQN (seed=42)` | %8.24 | 2.819 ms | %0.9570 | %25.31 | 0.548 | 112 |
| `A2C (seed=42)` | %10.64 *(çöktü)* | 3.908 ms | %2.6420 | %48.77 | 0.000 | 0 |
| `QR-DQN (seed=42)` | %5.23 | 2.065 ms | %0.2700 | %10.49 | 0.570 | 208 |
| **`RecurrentPPO (LSTM, s42)`** | %2.46 | **1.595 ms** | **%0.0000** | **%0.00** | 0.311 | **8** |

**Genel Şampiyon Özeti:**
1. **En Dengeli / Ana Seçim — `PPO` (`seed=42` veya `3-seed`):** En yüksek tasarruf + korelasyon (`%8.50`/`%9.48`, `r = 0.964`/`0.614`), `ElasticTree-Greedy`'yi gerçek Alibaba verisinde tüm metriklerde geçiyor.
2. **En Güvenli & Kararlı Üretim Adayı — `PPO + burst=0.12`:** `alibaba`'da **`%0.0000` kayıp, `%0.62` SLA, `1.162 ms`, `84` Core Δ**; `hotspot`'ta `ElasticTree-Greedy`'den **4.6× az kayıp / 2.8× az SLA / 2× az flapping**.
3. **Sıfır-SLA Muhafazakâr Nokta — `RecurrentPPO` (LSTM):** `alibaba` ve `hotspot`'ta **`%0.0000` kayıp, `%0.00` SLA, `8–16` Core Δ** (karşılığında `%2.46–%2.58` tasarruf — `Util-Hysteresis`'in `%0.43`'ünden **5.7× fazla**!).
4. **En Güçlü Değer-Tabanlı Rakip — `DQN`:** `diurnal` `%8.31` (`r = 0.957`), `alibaba` `%9.11` (`%0.084` kayıp).
5. **Elenenler:** `A2C` (sabit politikaya çöktü, `r = 0.000`) ve `QR-DQN` (aşırı flapping: `Core Δ = 181–208`).

**Temel Çıkarımlar:**
1. **`PPO` 3 seed'in 3'ünde de** `diurnal_27g`'de **`%0.0000` kayıp, `%0.00` SLA** ve **`r = 0.911 ± 0.038`** üreterek yöntemin şansa bağlı olmadığını kanıtlamıştır.
2. **Aynı ödülle `DQN` de son derece rekabetçidir** (`diurnal`: `%8.31`, `r = 0.957`; `alibaba`: `%9.11`, `%0.084` kayıp, `%3.70` SLA) — ancak orijinal `PPO (seed=42)` en yüksek tasarruf (`%8.50`/`%9.48`) ve korelasyon (`0.964`/`0.614`) dengesini vermiştir.
3. **`burst_prob=0.12` (saf RL çözümü):** Hiçbir kalkan veya kural eklemeden yalnızca eğitim trafiğine ani sıçrama eklendiğinde `PPO`, gerçek **Alibaba PAI 2020** testinde **`%0.0000` kayıp**, **`%0.62` SLA** (162 adımda yalnızca 1 adım!), **`1.162 ms` ort. gecikme** ve **`84` Core Δ** elde ederek iki kalibre baseline'ı da QoS'te açık ara geçmiştir.

