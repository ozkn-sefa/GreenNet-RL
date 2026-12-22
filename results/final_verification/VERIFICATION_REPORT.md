# GreenNet-RL Final — Gerçek Veri (Alibaba PAI 2020) Doğrulama Raporu

- **Kaynak İz:** `data/alibaba/pai_job_no_estimate_100K.csv` (`100,000` gerçek iş, `1104` adet 10 dk'lık dilim)
- **Sızıntısız Bölme:** %70 Train (`772`) | Embargo (`4`) | %15 Val (`162`) | Embargo (`4`) | **%15 Görülmemiş Test (`162`)**
- **Ölçekleme:** `p98` ölçekleyicisi yalnızca `Train` diliminden hesaplandı → `1.5 – 27.0 Gbps` gerçek `1 Gbps` full-duplex `Fat-Tree k=6` (`54 Gbps` exact bisection, `equal_split` ECMP)
- **Kalkan / Lookup Tablosu:** **KAPALI** (tamamen saf politika çıktısı)

## Karşılaştırma Tablosu (162 Görülmemiş Test Adımı)

| Politika | L/M/H Core | Korelasyon `r` | Benzersiz Core | `vs OSPF+EEE` (Net) | `vs Max Chassis` | CO₂ (kg/gün) | Ort. Gecikme | Kayıp | SLA İhlali | Core Δ |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **OSPF (9/9)** | `9.0 / 9.0 / 9.0` | **`0.000`** | `[9]` | **%0.00** | %6.75 | 0.00 | 0.997 ms | %0.0000 | %0.00 | 0 |
| **Static Heuristic** | `5.5 / 4.7 / 3.4` | **`-0.328`** | `[2, 4, 9]` | **%9.53** | %15.64 | 6.37 | 4.937 ms | %7.8950 | %35.19 | 76 |
| **Threshold Rule** | `8.9 / 8.9 / 9.0` | **`0.068`** | `[2, 7, 9]` | **%0.14** | %6.89 | 0.10 | 1.041 ms | %0.0581 | %0.62 | 11 |
| **PPO Cont-27G** | `3.3 / 4.5 / 5.0` | **`0.572`** | `[2, 3, 4, 6]` | **%10.05** | %16.13 | 6.72 | 1.843 ms | %0.6172 | %6.17 | 142 |
| **PPO Cont-27G-LowLat** | `3.3 / 4.7 / 5.6` | **`0.614`** | `[2, 4, 7, 8]` | **%9.48** | %15.60 | 6.34 | 1.657 ms | %0.2258 | %6.17 | 148 |

> **Akademik Not:** Watt/kWh/CO₂ metrikleri üretici datasheet aralıklarına dayalı analitik `[SIMULATED_ENERGY]` modelidir; donanım wattmetresiyle ölçülmemiştir. Alibaba PAI 2020 doğrudan ağ paketi değil GPU iş yoğunluğu zaman serisidir (trace-driven proxy).
