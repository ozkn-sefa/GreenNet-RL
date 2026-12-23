# GreenNet-RL — Çok Topolojili Kanıtlı Ana Model Seçimi Benchmark Raporu

**Oluşturulma Zamanı (UTC):** `2026-12-23T13:06:18.348632+00:00`  
**Topolojiler:** `fattree_k4, fattree_k6, nsfnet`  
**Aday Modeller:** `PPO, DQN, A2C, MASKABLEPPO, QRDQN`  
**Eğitim Adım Durakları:** `15k, 30k, 50k, 100k` (tek sürekli 100k yörünge üzerinden)  
**Eğitim Tohumları:** `[42, 123, 456]` (3 ayrık eğitim tohumu)  
**Görülmemiş Test Protokolü:** `5` ayrık test tohumu × `5` kalibre `hybrid_dc` trafik rejimi × `60` adım (`25` epizot / tohum)  
**Toplam Süre:** `6313.1 sn` (105.2 dk)  

---

## 1. Yönetici Özeti — Hangi Modeli Neden Ana Model Seçtik?

Tüm topolojiler (`fattree_k4, fattree_k6, nsfnet`) üzerinde 6 kriterli karar matrisi ortalamasına göre **Genel Kazanan Algoritma: `A2C`** (ortalama bileşik skor: **`80.98 / 100`**).

| Topoloji | Kazanan (Algoritma + Adım) | Bileşik Skor (/100) | Enerji Tasarrufu (%) | SLA İhlali (%) (OSPF) | Switch Toggle | SafeFilter Override (%) | Çıkarım (ms/adım) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Fat-Tree k=4** | **`PPO_15k`** | **77.28** | 11.20% | 16.89% (16.47%) | 7.17 | 22.13% | 0.336 |
| **Fat-Tree k=6** | **`A2C_50k`** | **76.62** | 11.38% | 19.02% (18.93%) | 12.25 | 9.02% | 0.320 |
| **NSFNET (WAN)** | **`QRDQN_100k`** | **99.53** | 0.00% | 18.60% (18.60%) | 0.00 | 0.00% | 0.245 |

### Algoritma Bazlı Genel Ortalama Skor (Tüm Topolojilerde En İyi Durak Ortalaması)

| Algoritma | Ortalama Bileşik Skor (/100) | Kazandığı Topoloji Sayısı |
|---|---:|---:|
| **A2C** | 80.98 | 1 / 3 |
| **MASKABLEPPO** | 77.01 | 0 / 3 |
| **QRDQN** | 76.83 | 1 / 3 |
| **PPO** | 74.68 | 1 / 3 |
| **DQN** | 73.55 | 0 / 3 |

**Karar Matrisi Ağırlıkları:** Enerji Tasarrufu `%25`, SLA Koruması `%25`, Kararlılık (Switch Toggle) `%20`, Ham Politika Güvenliği (SafeFilter Override %) `%15`, Çoklu-Tohum Tutarlılığı `%10`, Çıkarım Hızı `%5`.

---

## 2. Fat-Tree k=4 (`fattree_k4`) — Detaylı Karşılaştırma

### A. Referans (Baseline) Yöntemler

| Politika | Ort. Güç (W) | Enerji Tasarrufu (%) | Ort. Gecikme (ms) | P95 Gecikme (ms) | SLA İhlali (%) | Switch Toggle |
|---|---:|---:|---:|---:|---:|---:|
| OSPF (ECMP) | 2986.1 | 0.00 | 2.222 | 6.768 | 16.47 | 0.00 |
| ElasticTree-Greedy (NSDI'10) | 2660.1 | 11.07 | 2.280 | 6.866 | 16.80 | 4.44 |
| Threshold | 2599.0 | 13.04 | 2.489 | 7.496 | 17.93 | 6.76 |
| Static Heuristic | 2786.1 | 6.73 | 2.356 | 7.035 | 17.20 | 33.40 |

### B. Çoklu-RL (PPO / DQN / A2C / MaskablePPO / QRDQN) — 15k / 30k / 50k / 100k Karar Matrisi (+ SafeFilter)

| Aday | Bileşik Skor | Tasarruf (%) [95% GA] | SLA (%) | P95 Gecikme (ms) | Toggle | Override (%) | Tohum Std (Tasarruf) | Çıkarım (ms) | Eğitim (sn) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PPO_15k ★** | 77.28 | 11.20 [9.95, 12.41] | 16.89 | 7.175 | 7.17 | 22.13 | 0.004 | 0.336 | 97.4 |
| **DQN_50k** | 70.15 | 11.20 [9.95, 12.41] | 16.93 | 7.183 | 6.35 | 17.13 | 0.000 | 0.165 | 305.3 |
| **MASKABLEPPO_30k** | 69.90 | 11.20 [9.95, 12.40] | 16.93 | 7.130 | 6.99 | 0.00 | 0.005 | 0.859 | 399.6 |
| **QRDQN_15k** | 69.61 | 11.19 [9.94, 12.40] | 16.91 | 7.183 | 6.11 | 16.67 | 0.013 | 0.515 | 465.1 |
| **A2C_50k** | 67.49 | 11.20 [9.95, 12.41] | 16.93 | 7.187 | 5.97 | 23.27 | 0.000 | 0.361 | 319.5 |
| **DQN_30k** | 66.47 | 11.20 [9.95, 12.41] | 16.93 | 7.183 | 6.35 | 23.20 | 0.000 | 0.192 | 186.0 |
| **DQN_15k** | 66.30 | 11.20 [9.95, 12.41] | 16.93 | 7.183 | 6.35 | 22.71 | 0.000 | 0.205 | 85.9 |
| **A2C_15k** | 66.15 | 11.20 [9.95, 12.41] | 16.93 | 7.184 | 6.27 | 23.27 | 0.000 | 0.357 | 89.2 |
| **A2C_30k** | 65.84 | 11.20 [9.95, 12.41] | 16.93 | 7.182 | 6.27 | 23.27 | 0.000 | 0.344 | 190.9 |
| **MASKABLEPPO_50k** | 65.80 | 11.19 [9.95, 12.40] | 16.93 | 7.156 | 7.33 | 0.00 | 0.009 | 1.020 | 681.0 |
| **A2C_100k** | 65.51 | 11.20 [9.95, 12.41] | 16.93 | 7.181 | 6.77 | 20.02 | 0.000 | 0.343 | 632.3 |
| **QRDQN_30k** | 64.61 | 11.20 [9.95, 12.41] | 16.93 | 7.183 | 6.35 | 23.27 | 0.000 | 0.613 | 961.3 |
| **PPO_30k** | 61.81 | 11.20 [9.95, 12.41] | 16.93 | 7.178 | 7.20 | 23.25 | 0.000 | 0.392 | 207.7 |
| **DQN_100k** | 61.63 | 11.20 [9.95, 12.41] | 16.93 | 7.184 | 7.20 | 23.27 | 0.000 | 0.218 | 606.0 |
| **PPO_100k** | 55.60 | 11.19 [9.95, 12.40] | 16.93 | 7.179 | 7.20 | 21.36 | 0.008 | 0.375 | 669.3 |
| **MASKABLEPPO_15k** | 50.90 | 11.18 [9.94, 12.39] | 16.96 | 7.155 | 6.37 | 0.00 | 0.020 | 1.206 | 184.5 |
| **PPO_50k** | 49.23 | 11.19 [9.95, 12.40] | 16.93 | 7.177 | 7.01 | 23.18 | 0.020 | 0.379 | 348.7 |
| **QRDQN_100k** | 47.62 | 11.20 [9.95, 12.41] | 16.93 | 7.199 | 9.71 | 17.18 | 0.001 | 0.496 | 3160.2 |
| **QRDQN_50k** | 47.49 | 11.19 [9.94, 12.40] | 16.89 | 7.200 | 10.37 | 16.25 | 0.016 | 0.468 | 1590.0 |
| **MASKABLEPPO_100k** | 47.11 | 11.17 [9.92, 12.37] | 16.91 | 7.124 | 8.12 | 0.00 | 0.020 | 1.318 | 1376.5 |

### C. Eşleştirilmiş İstatistiksel Testler (Kazanan: `PPO_15k`)

| Karşılaştırma | Metrik | Ort. Fark [95% GA] | Paired t (p) | Wilcoxon (p) | Cohen's d | Anlamlı (p<0.05) |
|---|---|---:|---:|---:|---:|---|
| PPO_15k vs OSPF (ECMP) | Enerji Tasarrufu (%) | +11.199 [+8.995, +13.228] | 10.02 (0) | 2.7e-05 | 2.005 | Evet |
| PPO_15k vs OSPF (ECMP) | SLA İhlali (%) | +0.422 [+0.133, +0.799] | 2.32 (0.02934) | 0.0625 | 0.464 | Evet |
| PPO_15k vs OSPF (ECMP) | Switch Toggle | +7.173 [+4.920, +9.680] | 5.61 (9e-06) | 2.3e-05 | 1.121 | Evet |
| PPO_15k vs OSPF (ECMP) | Override (%) | +22.135 [+8.844, +36.469] | 3.04 (0.005661) | 1.1e-05 | 0.608 | Evet |
| PPO_15k vs ElasticTree-Greedy (NSDI'10) | Enerji Tasarrufu (%) | +0.127 [+0.049, +0.197] | 3.30 (0.003047) | 0.009643 | 0.659 | Evet |
| PPO_15k vs ElasticTree-Greedy (NSDI'10) | SLA İhlali (%) | +0.088 [-0.246, +0.398] | 0.54 (0.5926) | 0.875 | 0.108 | Hayır |
| PPO_15k vs ElasticTree-Greedy (NSDI'10) | Switch Toggle | +2.733 [+0.853, +4.895] | 2.56 (0.01719) | 0.008789 | 0.512 | Evet |
| PPO_15k vs ElasticTree-Greedy (NSDI'10) | Override (%) | +22.135 [+8.844, +36.469] | 3.04 (0.005661) | 1.1e-05 | 0.608 | Evet |
| PPO_15k vs DQN_50k (+SafeFilter) | Enerji Tasarrufu (%) | -0.002 [-0.006, +0.000] | -1.00 (0.3273) | 1 | -0.200 | Hayır |
| PPO_15k vs DQN_50k (+SafeFilter) | SLA İhlali (%) | -0.044 [-0.133, +0.000] | -1.00 (0.3273) | 1 | -0.200 | Hayır |
| PPO_15k vs DQN_50k (+SafeFilter) | Switch Toggle | +0.827 [+0.293, +1.493] | 2.64 (0.0144) | 0.01562 | 0.528 | Evet |
| PPO_15k vs DQN_50k (+SafeFilter) | Override (%) | +5.000 [+1.067, +9.245] | 2.32 (0.02921) | 0.1562 | 0.464 | Evet |
| PPO_15k vs A2C_50k (+SafeFilter) | Enerji Tasarrufu (%) | -0.002 [-0.006, +0.000] | -1.00 (0.3273) | 1 | -0.200 | Hayır |
| PPO_15k vs A2C_50k (+SafeFilter) | SLA İhlali (%) | -0.044 [-0.133, +0.000] | -1.00 (0.3273) | 1 | -0.200 | Hayır |
| PPO_15k vs A2C_50k (+SafeFilter) | Switch Toggle | +1.200 [+0.400, +2.133] | 2.63 (0.01451) | 0.01562 | 0.527 | Evet |
| PPO_15k vs A2C_50k (+SafeFilter) | Override (%) | -1.134 [-2.001, -0.400] | -2.66 (0.0137) | 0.003906 | -0.532 | Evet |
| PPO_15k vs MASKABLEPPO_30k (+SafeFilter) | Enerji Tasarrufu (%) | +0.004 [-0.004, +0.011] | 0.86 (0.3971) | 0.625 | 0.172 | Hayır |
| PPO_15k vs MASKABLEPPO_30k (+SafeFilter) | SLA İhlali (%) | -0.044 [-0.133, +0.000] | -1.00 (0.3273) | 1 | -0.200 | Hayır |
| PPO_15k vs MASKABLEPPO_30k (+SafeFilter) | Switch Toggle | +0.187 [-0.213, +0.613] | 0.86 (0.3962) | 0.4453 | 0.173 | Hayır |
| PPO_15k vs MASKABLEPPO_30k (+SafeFilter) | Override (%) | +22.135 [+8.844, +36.469] | 3.04 (0.005661) | 1.1e-05 | 0.608 | Evet |
| PPO_15k vs QRDQN_15k (+SafeFilter) | Enerji Tasarrufu (%) | +0.007 [+0.000, +0.018] | 1.37 (0.182) | 0.25 | 0.275 | Hayır |
| PPO_15k vs QRDQN_15k (+SafeFilter) | SLA İhlali (%) | -0.022 [-0.133, +0.066] | -0.44 (0.6628) | 1 | -0.088 | Hayır |
| PPO_15k vs QRDQN_15k (+SafeFilter) | Switch Toggle | +1.067 [+0.480, +1.733] | 3.12 (0.004681) | 0.001953 | 0.624 | Evet |
| PPO_15k vs QRDQN_15k (+SafeFilter) | Override (%) | +5.466 [+1.289, +9.866] | 2.46 (0.02126) | 0.05566 | 0.493 | Evet |

---

## 3. Fat-Tree k=6 (`fattree_k6`) — Detaylı Karşılaştırma

### A. Referans (Baseline) Yöntemler

| Politika | Ort. Güç (W) | Enerji Tasarrufu (%) | Ort. Gecikme (ms) | P95 Gecikme (ms) | SLA İhlali (%) | Switch Toggle |
|---|---:|---:|---:|---:|---:|---:|
| OSPF (ECMP) | 6761.5 | 0.00 | 1.729 | 4.565 | 18.93 | 0.00 |
| ElasticTree-Greedy (NSDI'10) | 5869.5 | 13.39 | 1.806 | 5.043 | 19.33 | 9.08 |
| Threshold | 5951.3 | 12.16 | 1.764 | 4.802 | 18.80 | 14.16 |
| Static Heuristic | 6250.7 | 7.59 | 1.843 | 4.875 | 19.13 | 81.68 |

### B. Çoklu-RL (PPO / DQN / A2C / MaskablePPO / QRDQN) — 15k / 30k / 50k / 100k Karar Matrisi (+ SafeFilter)

| Aday | Bileşik Skor | Tasarruf (%) [95% GA] | SLA (%) | P95 Gecikme (ms) | Toggle | Override (%) | Tohum Std (Tasarruf) | Çıkarım (ms) | Eğitim (sn) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A2C_50k ★** | 76.62 | 11.38 [10.10, 12.64] | 19.02 | 4.658 | 12.25 | 9.02 | 0.261 | 0.320 | 541.6 |
| **MASKABLEPPO_30k** | 67.08 | 10.07 [8.90, 11.25] | 18.98 | 4.619 | 24.07 | 0.00 | 0.726 | 0.721 | 539.6 |
| **MASKABLEPPO_50k** | 63.51 | 10.08 [8.91, 11.25] | 18.98 | 4.652 | 29.81 | 0.00 | 0.483 | 0.650 | 913.9 |
| **QRDQN_30k** | 61.36 | 10.77 [9.51, 12.02] | 19.00 | 4.635 | 18.73 | 9.34 | 1.589 | 0.256 | 915.7 |
| **A2C_100k** | 56.68 | 10.43 [9.14, 11.71] | 19.02 | 4.635 | 18.72 | 15.49 | 0.228 | 0.377 | 1052.3 |
| **MASKABLEPPO_15k** | 55.38 | 10.19 [9.04, 11.34] | 19.02 | 4.623 | 20.79 | 0.00 | 1.317 | 0.769 | 261.4 |
| **QRDQN_50k** | 53.86 | 10.62 [9.38, 11.84] | 19.02 | 4.642 | 21.47 | 10.16 | 1.123 | 0.319 | 1499.8 |
| **DQN_100k** | 52.05 | 8.92 [7.86, 10.04] | 18.98 | 4.641 | 15.71 | 15.49 | 1.732 | 0.197 | 1190.2 |
| **DQN_30k** | 51.03 | 8.73 [7.72, 9.73] | 19.02 | 4.635 | 10.77 | 9.56 | 0.867 | 0.208 | 355.0 |
| **PPO_50k** | 50.26 | 9.22 [8.12, 10.33] | 18.98 | 4.645 | 19.47 | 17.89 | 1.337 | 0.352 | 584.8 |
| **A2C_30k** | 49.47 | 8.90 [7.87, 9.92] | 19.02 | 4.634 | 8.99 | 14.62 | 1.033 | 0.335 | 317.7 |
| **A2C_15k** | 47.06 | 9.10 [8.04, 10.11] | 19.02 | 4.634 | 8.39 | 22.34 | 0.963 | 0.366 | 146.2 |
| **DQN_50k** | 46.56 | 8.75 [7.75, 9.74] | 19.00 | 4.639 | 13.31 | 22.34 | 0.790 | 0.227 | 607.3 |
| **QRDQN_15k** | 45.95 | 9.52 [8.45, 10.62] | 19.04 | 4.614 | 7.71 | 22.38 | 0.963 | 0.253 | 451.9 |
| **PPO_30k** | 45.91 | 9.84 [8.70, 10.98] | 19.02 | 4.642 | 15.49 | 19.00 | 1.399 | 0.328 | 340.0 |
| **PPO_15k** | 45.63 | 8.79 [7.78, 9.81] | 19.02 | 4.635 | 9.15 | 20.58 | 0.565 | 0.430 | 156.1 |
| **DQN_15k** | 44.31 | 8.84 [7.84, 9.86] | 19.02 | 4.635 | 9.60 | 22.34 | 0.878 | 0.228 | 163.4 |
| **PPO_100k** | 43.12 | 9.48 [8.36, 10.58] | 19.00 | 4.639 | 25.60 | 18.76 | 0.849 | 0.369 | 1140.5 |
| **MASKABLEPPO_100k** | 42.80 | 9.24 [8.17, 10.29] | 19.02 | 4.644 | 29.00 | 0.00 | 0.089 | 1.064 | 1797.8 |
| **QRDQN_100k** | 36.81 | 10.65 [9.38, 11.91] | 19.07 | 4.643 | 22.57 | 9.00 | 1.663 | 0.531 | 3623.0 |

### C. Eşleştirilmiş İstatistiksel Testler (Kazanan: `A2C_50k`)

| Karşılaştırma | Metrik | Ort. Fark [95% GA] | Paired t (p) | Wilcoxon (p) | Cohen's d | Anlamlı (p<0.05) |
|---|---|---:|---:|---:|---:|---|
| A2C_50k vs OSPF (ECMP) | Enerji Tasarrufu (%) | +11.379 [+9.058, +13.368] | 9.67 (0) | 2e-06 | 1.934 | Evet |
| A2C_50k vs OSPF (ECMP) | SLA İhlali (%) | +0.089 [+0.000, +0.245] | 1.28 (0.2129) | 0.5 | 0.256 | Hayır |
| A2C_50k vs OSPF (ECMP) | Switch Toggle | +12.253 [+8.493, +16.480] | 6.11 (3e-06) | 8.4e-05 | 1.222 | Evet |
| A2C_50k vs OSPF (ECMP) | Override (%) | +9.025 [+4.468, +14.203] | 3.41 (0.002284) | 8e-06 | 0.683 | Evet |
| A2C_50k vs ElasticTree-Greedy (NSDI'10) | Enerji Tasarrufu (%) | -2.014 [-2.481, -1.563] | -8.59 (0) | 1e-06 | -1.718 | Evet |
| A2C_50k vs ElasticTree-Greedy (NSDI'10) | SLA İhlali (%) | -0.311 [-0.689, +0.000] | -1.74 (0.09461) | 0.25 | -0.348 | Hayır |
| A2C_50k vs ElasticTree-Greedy (NSDI'10) | Switch Toggle | +3.173 [+0.560, +5.653] | 2.42 (0.02338) | 0.000986 | 0.484 | Evet |
| A2C_50k vs ElasticTree-Greedy (NSDI'10) | Override (%) | +9.025 [+4.468, +14.203] | 3.41 (0.002284) | 8e-06 | 0.683 | Evet |
| A2C_50k vs PPO_50k (+SafeFilter) | Enerji Tasarrufu (%) | +2.163 [+1.702, +2.598] | 9.09 (0) | 2e-06 | 1.817 | Evet |
| A2C_50k vs PPO_50k (+SafeFilter) | SLA İhlali (%) | +0.044 [+0.000, +0.111] | 1.44 (0.1615) | 0.5 | 0.289 | Hayır |
| A2C_50k vs PPO_50k (+SafeFilter) | Switch Toggle | -7.213 [-9.787, -4.773] | -5.72 (7e-06) | 8.8e-05 | -1.144 | Evet |
| A2C_50k vs PPO_50k (+SafeFilter) | Override (%) | -8.867 [-16.022, -2.422] | -2.52 (0.01892) | 0.001953 | -0.503 | Evet |
| A2C_50k vs DQN_100k (+SafeFilter) | Enerji Tasarrufu (%) | +2.456 [+1.951, +2.899] | 9.64 (0) | 2e-06 | 1.928 | Evet |
| A2C_50k vs DQN_100k (+SafeFilter) | SLA İhlali (%) | +0.044 [+0.000, +0.111] | 1.44 (0.1615) | 0.5 | 0.289 | Hayır |
| A2C_50k vs DQN_100k (+SafeFilter) | Switch Toggle | -3.453 [-5.080, -2.013] | -4.31 (0.000242) | 0.000268 | -0.861 | Evet |
| A2C_50k vs DQN_100k (+SafeFilter) | Override (%) | -6.467 [-11.711, -1.334] | -2.44 (0.02252) | 0.02734 | -0.488 | Evet |
| A2C_50k vs MASKABLEPPO_30k (+SafeFilter) | Enerji Tasarrufu (%) | +1.311 [+0.962, +1.674] | 7.16 (0) | 2e-06 | 1.431 | Evet |
| A2C_50k vs MASKABLEPPO_30k (+SafeFilter) | SLA İhlali (%) | +0.044 [+0.000, +0.134] | 1.00 (0.3273) | 1 | 0.200 | Hayır |
| A2C_50k vs MASKABLEPPO_30k (+SafeFilter) | Switch Toggle | -11.813 [-16.641, -7.347] | -4.83 (6.4e-05) | 8.8e-05 | -0.966 | Evet |
| A2C_50k vs MASKABLEPPO_30k (+SafeFilter) | Override (%) | +9.025 [+4.468, +14.203] | 3.41 (0.002284) | 8e-06 | 0.683 | Evet |
| A2C_50k vs QRDQN_30k (+SafeFilter) | Enerji Tasarrufu (%) | +0.611 [+0.434, +0.773] | 6.86 (0) | 4e-06 | 1.372 | Evet |
| A2C_50k vs QRDQN_30k (+SafeFilter) | SLA İhlali (%) | +0.022 [+0.000, +0.066] | 1.00 (0.3273) | 1 | 0.200 | Hayır |
| A2C_50k vs QRDQN_30k (+SafeFilter) | Switch Toggle | -6.480 [-9.387, -3.760] | -4.37 (0.000206) | 0.000189 | -0.874 | Evet |
| A2C_50k vs QRDQN_30k (+SafeFilter) | Override (%) | -0.311 [-0.644, -0.044] | -1.98 (0.05951) | 0.04297 | -0.396 | Evet |

---

## 4. NSFNET (WAN) (`nsfnet`) — Detaylı Karşılaştırma

### A. Referans (Baseline) Yöntemler

| Politika | Ort. Güç (W) | Enerji Tasarrufu (%) | Ort. Gecikme (ms) | P95 Gecikme (ms) | SLA İhlali (%) | Switch Toggle |
|---|---:|---:|---:|---:|---:|---:|
| OSPF (ECMP) | 2106.8 | 0.00 | 14.456 | 25.492 | 18.60 | 0.00 |
| ElasticTree-Greedy (NSDI'10) | 1772.1 | 16.17 | 16.889 | 32.279 | 95.00 | 3.68 |
| Threshold | 1704.2 | 19.23 | 17.323 | 33.686 | 100.00 | 7.68 |
| Static Heuristic | 1900.0 | 9.88 | 15.555 | 28.472 | 74.73 | 33.08 |

### B. Çoklu-RL (PPO / DQN / A2C / MaskablePPO / QRDQN) — 15k / 30k / 50k / 100k Karar Matrisi (+ SafeFilter)

| Aday | Bileşik Skor | Tasarruf (%) [95% GA] | SLA (%) | P95 Gecikme (ms) | Toggle | Override (%) | Tohum Std (Tasarruf) | Çıkarım (ms) | Eğitim (sn) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **QRDQN_100k ★** | 99.53 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.245 | 2726.7 |
| **A2C_15k** | 98.82 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.384 | 77.0 |
| **A2C_50k** | 98.63 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.421 | 273.8 |
| **QRDQN_50k** | 98.52 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.443 | 1602.7 |
| **DQN_15k** | 98.44 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.214 | 81.2 |
| **QRDQN_30k** | 98.27 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.492 | 965.8 |
| **DQN_50k** | 97.99 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.153 | 284.6 |
| **QRDQN_15k** | 97.85 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.575 | 471.1 |
| **DQN_30k** | 97.82 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.180 | 172.6 |
| **A2C_100k** | 97.37 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.266 | 528.2 |
| **PPO_15k** | 96.49 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.04 | 0.000 | 0.357 | 81.0 |
| **DQN_100k** | 96.18 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.203 | 552.9 |
| **A2C_30k** | 95.84 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.279 | 158.9 |
| **MASKABLEPPO_15k** | 94.04 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 1.133 | 193.7 |
| **PPO_50k** | 93.56 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.388 | 301.2 |
| **MASKABLEPPO_30k** | 92.65 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 1.099 | 408.6 |
| **MASKABLEPPO_50k** | 87.23 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 1.133 | 689.6 |
| **MASKABLEPPO_100k** | 85.48 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 1.040 | 1343.5 |
| **PPO_100k** | 82.27 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.47 | 0.000 | 0.415 | 590.6 |
| **PPO_30k** | 80.85 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.69 | 0.000 | 0.361 | 175.8 |

### C. Eşleştirilmiş İstatistiksel Testler (Kazanan: `QRDQN_100k`)

| Karşılaştırma | Metrik | Ort. Fark [95% GA] | Paired t (p) | Wilcoxon (p) | Cohen's d | Anlamlı (p<0.05) |
|---|---|---:|---:|---:|---:|---|
| QRDQN_100k vs OSPF (ECMP) | Enerji Tasarrufu (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs OSPF (ECMP) | SLA İhlali (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs OSPF (ECMP) | Switch Toggle | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs OSPF (ECMP) | Override (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs ElasticTree-Greedy (NSDI'10) | Enerji Tasarrufu (%) | -16.168 [-19.174, -12.966] | -9.94 (0) | 4e-05 | -1.989 | Evet |
| QRDQN_100k vs ElasticTree-Greedy (NSDI'10) | SLA İhlali (%) | -76.402 [-90.602, -61.200] | -9.87 (0) | 3.2e-05 | -1.974 | Evet |
| QRDQN_100k vs ElasticTree-Greedy (NSDI'10) | Switch Toggle | -3.680 [-4.680, -2.760] | -7.47 (0) | 2e-05 | -1.495 | Evet |
| QRDQN_100k vs ElasticTree-Greedy (NSDI'10) | Override (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs PPO_15k (+SafeFilter) | Enerji Tasarrufu (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs PPO_15k (+SafeFilter) | SLA İhlali (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs PPO_15k (+SafeFilter) | Switch Toggle | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs PPO_15k (+SafeFilter) | Override (%) | -0.044 [-0.111, +0.000] | -1.44 (0.1615) | 0.5 | -0.289 | Hayır |
| QRDQN_100k vs DQN_15k (+SafeFilter) | Enerji Tasarrufu (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs DQN_15k (+SafeFilter) | SLA İhlali (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs DQN_15k (+SafeFilter) | Switch Toggle | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs DQN_15k (+SafeFilter) | Override (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs A2C_15k (+SafeFilter) | Enerji Tasarrufu (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs A2C_15k (+SafeFilter) | SLA İhlali (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs A2C_15k (+SafeFilter) | Switch Toggle | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs A2C_15k (+SafeFilter) | Override (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs MASKABLEPPO_15k (+SafeFilter) | Enerji Tasarrufu (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs MASKABLEPPO_15k (+SafeFilter) | SLA İhlali (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs MASKABLEPPO_15k (+SafeFilter) | Switch Toggle | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| QRDQN_100k vs MASKABLEPPO_15k (+SafeFilter) | Override (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |

---

## Üretilen 300 DPI Grafikler
- `results/figures/model_selection_step_curves.png`
- `results/figures/model_selection_scorecard.png`
- `results/figures/model_selection_pareto_all_topos.png`
