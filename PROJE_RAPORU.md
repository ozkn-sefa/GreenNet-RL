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
5. **İsteğe Bağlı Ek Test:** Alibaba PAI 2020 eğrisi simülatörde tam doğrulanmıştır; Mininet koşusu `diurnal` profiliyle tamamlanmış olup `PROFILE=alibaba` komutuyla gerçek OVS üzerinde de tek adımda çalıştırılabilir.

