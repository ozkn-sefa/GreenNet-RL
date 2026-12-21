# GreenNet-RL Eğitim Adımı Karşılaştırma Raporu (15k / 30k / 50k / 100k)

Aynı PPO eğitim yörüngesi (`Fat-Tree k=4`, `seed=42`, `VecNormalize`) üzerinde 15.000, 30.000, 50.000 ve 100.000. adımlarda kaydedilen modeller, eğitimde hiç görülmemiş **5 ayrık test tohumu × 9 senaryo** (120 adım = 24 saat) üzerinde karşılaştırılmıştır.

## Genel Karşılaştırma Tablosu (Tüm Senaryolar Ortalaması)

| Ajan | Eğitim Süresi (sn) | Enerji Tasarrufu (%) | Ort. Gecikme (ms) | Paket Kaybı (%) | SLA İhlali (%) | Switch Toggle |
|---|---:|---:|---:|---:|---:|---:|
| OSPF / ECMP | - | 0.00 ± 0.00 | 6.62 ± 0.31 | 13.70 ± 1.19 | 22.88 | 0.5 |
| Threshold | - | 11.03 ± 0.06 | 7.71 ± 0.39 | 17.24 ± 1.61 | 28.38 | 40.4 |
| PPO 15k (raw) | 123.0 | 5.75 ± 0.06 | 7.63 ± 0.34 | 15.67 ± 1.19 | 25.52 | 258.6 |
| PPO 15k + SafeFilter | 123.0 | 3.75 ± 0.10 | 6.91 ± 0.37 | 14.28 ± 1.27 | 23.92 | 172.0 |
| PPO 30k (raw) | 220.4 | 8.90 ± 0.08 | 7.67 ± 0.37 | 15.86 ± 1.36 | 25.83 | 59.5 |
| PPO 30k + SafeFilter | 220.4 | 6.05 ± 0.07 | 6.91 ± 0.37 | 14.29 ± 1.37 | 24.08 | 41.0 |
| PPO 50k (raw) | 334.4 | 8.80 ± 0.09 | 8.03 ± 0.40 | 16.97 ± 1.62 | 28.17 | 244.8 |
| PPO 50k + SafeFilter | 334.4 | 6.03 ± 0.07 | 7.05 ± 0.35 | 14.68 ± 1.45 | 24.69 | 179.2 |
| PPO 100k (raw) | 627.3 | 8.74 ± 0.11 | 8.01 ± 0.37 | 17.08 ± 1.31 | 27.83 | 275.1 |
| PPO 100k + SafeFilter | 627.3 | 6.13 ± 0.08 | 7.06 ± 0.34 | 14.53 ± 1.49 | 24.62 | 209.0 |

## Neden Bu Adım Sayısını Seçtik?

- **En Dengeli Aday (`PPO 30k + SafeFilter`):** `%6.05` enerji tasarrufu, `6.91 ms` ortalama gecikme (OSPF: `6.62 ms`), `%14.29` paket kaybı (OSPF: `%13.70`) ve `41.0` anahtar aç-kapa ile enerji–kalite–kararlılık dengesinde en iyi sonucu vermiştir.
- Grafik: `results/figures/step_study_comparison.png`
