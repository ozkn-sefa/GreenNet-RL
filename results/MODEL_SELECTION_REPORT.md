# GreenNet-RL — Çok Topolojili Kanıtlı Ana Model Seçimi Benchmark Raporu

**Oluşturulma Zamanı (UTC):** `2026-12-23T08:04:06.837726+00:00`  
**Topolojiler:** `fattree_k4, fattree_k6, nsfnet`  
**Aday Modeller:** `PPO, DQN, A2C`  
**Eğitim Adım Durakları:** `15k, 30k, 50k, 100k` (tek sürekli 100k yörünge üzerinden)  
**Eğitim Tohumları:** `[42, 123, 456]` (3 ayrık eğitim tohumu)  
**Görülmemiş Test Protokolü:** `5` ayrık test tohumu × `5` kalibre `hybrid_dc` trafik rejimi × `60` adım (`25` epizot / tohum)  
**Toplam Süre:** `3011.8 sn` (50.2 dk)  

---

## 1. Yönetici Özeti — Hangi Modeli Neden Ana Model Seçtik?

Tüm topolojiler (`fattree_k4, fattree_k6, nsfnet`) üzerinde 6 kriterli karar matrisi ortalamasına göre **Genel Kazanan Algoritma: `A2C`** (ortalama bileşik skor: **`73.06 / 100`**).

| Topoloji | Kazanan (Algoritma + Adım) | Bileşik Skor (/100) | Enerji Tasarrufu (%) | SLA İhlali (%) (OSPF) | Switch Toggle | SafeFilter Override (%) | Çıkarım (ms/adım) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Fat-Tree k=4** | **`DQN_50k`** | **67.15** | 11.20% | 16.93% (16.47%) | 6.35 | 17.13% | 0.165 |
| **Fat-Tree k=6** | **`A2C_50k`** | **67.87** | 11.38% | 19.02% (18.93%) | 12.25 | 9.02% | 0.320 |
| **NSFNET (WAN)** | **`DQN_15k`** | **96.86** | 0.00% | 18.60% (18.60%) | 0.00 | 0.00% | 0.214 |

### Algoritma Bazlı Genel Ortalama Skor (Tüm Topolojilerde En İyi Durak Ortalaması)

| Algoritma | Ortalama Bileşik Skor (/100) | Kazandığı Topoloji Sayısı |
|---|---:|---:|
| **A2C** | 73.06 | 1 / 3 |
| **DQN** | 71.67 | 2 / 3 |
| **PPO** | 65.55 | 0 / 3 |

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

### B. PPO vs DQN vs A2C — 15k / 30k / 50k / 100k Karar Matrisi (+ SafeFilter, Çoklu Tohum Ortalaması)

| Aday | Bileşik Skor | Tasarruf (%) [95% GA] | SLA (%) | P95 Gecikme (ms) | Toggle | Override (%) | Tohum Std (Tasarruf) | Çıkarım (ms) | Eğitim (sn) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DQN_50k ★** | 67.15 | 11.20 [9.95, 12.41] | 16.93 | 7.183 | 6.35 | 17.13 | 0.000 | 0.165 | 305.3 |
| **PPO_15k** | 58.57 | 11.20 [9.95, 12.41] | 16.89 | 7.175 | 7.17 | 22.13 | 0.004 | 0.336 | 97.4 |
| **A2C_50k** | 55.64 | 11.20 [9.95, 12.41] | 16.93 | 7.187 | 5.97 | 23.27 | 0.000 | 0.361 | 319.5 |
| **DQN_30k** | 53.03 | 11.20 [9.95, 12.41] | 16.93 | 7.183 | 6.35 | 23.20 | 0.000 | 0.192 | 186.0 |
| **DQN_15k** | 52.34 | 11.20 [9.95, 12.41] | 16.93 | 7.183 | 6.35 | 22.71 | 0.000 | 0.205 | 85.9 |
| **A2C_15k** | 50.84 | 11.20 [9.95, 12.41] | 16.93 | 7.184 | 6.27 | 23.27 | 0.000 | 0.357 | 89.2 |
| **A2C_30k** | 49.73 | 11.20 [9.95, 12.41] | 16.93 | 7.182 | 6.27 | 23.27 | 0.000 | 0.344 | 190.9 |
| **A2C_100k** | 48.99 | 11.20 [9.95, 12.41] | 16.93 | 7.181 | 6.77 | 20.02 | 0.000 | 0.343 | 632.3 |
| **DQN_100k** | 35.32 | 11.20 [9.95, 12.41] | 16.93 | 7.184 | 7.20 | 23.27 | 0.000 | 0.218 | 606.0 |
| **PPO_30k** | 35.05 | 11.20 [9.95, 12.41] | 16.93 | 7.178 | 7.20 | 23.25 | 0.000 | 0.392 | 207.7 |
| **PPO_100k** | 21.08 | 11.19 [9.95, 12.40] | 16.93 | 7.179 | 7.20 | 21.36 | 0.008 | 0.375 | 669.3 |
| **PPO_50k** | 3.56 | 11.19 [9.95, 12.40] | 16.93 | 7.177 | 7.01 | 23.18 | 0.020 | 0.379 | 348.7 |

### C. Eşleştirilmiş İstatistiksel Testler (Kazanan: `DQN_50k`)

| Karşılaştırma | Metrik | Ort. Fark [95% GA] | Paired t (p) | Wilcoxon (p) | Cohen's d | Anlamlı (p<0.05) |
|---|---|---:|---:|---:|---:|---|
| DQN_50k vs OSPF (ECMP) | Enerji Tasarrufu (%) | +11.201 [+9.002, +13.228] | 10.03 (0) | 2.7e-05 | 2.006 | Evet |
| DQN_50k vs OSPF (ECMP) | SLA İhlali (%) | +0.466 [+0.133, +0.866] | 2.28 (0.03168) | 0.0625 | 0.456 | Evet |
| DQN_50k vs OSPF (ECMP) | Switch Toggle | +6.347 [+4.360, +8.480] | 5.78 (6e-06) | 2.3e-05 | 1.156 | Evet |
| DQN_50k vs OSPF (ECMP) | Override (%) | +17.135 [+7.958, +27.626] | 3.28 (0.003172) | 1.1e-05 | 0.656 | Evet |
| DQN_50k vs ElasticTree-Greedy (NSDI'10) | Enerji Tasarrufu (%) | +0.129 [+0.050, +0.199] | 3.38 (0.002462) | 0.01038 | 0.676 | Evet |
| DQN_50k vs ElasticTree-Greedy (NSDI'10) | SLA İhlali (%) | +0.132 [-0.134, +0.398] | 1.00 (0.3295) | 0.875 | 0.199 | Hayır |
| DQN_50k vs ElasticTree-Greedy (NSDI'10) | Switch Toggle | +1.907 [+0.400, +3.560] | 2.29 (0.03078) | 0.02075 | 0.459 | Evet |
| DQN_50k vs ElasticTree-Greedy (NSDI'10) | Override (%) | +17.135 [+7.958, +27.626] | 3.28 (0.003172) | 1.1e-05 | 0.656 | Evet |
| DQN_50k vs PPO_15k (+SafeFilter) | Enerji Tasarrufu (%) | +0.002 [+0.000, +0.006] | 1.00 (0.3273) | 1 | 0.200 | Hayır |
| DQN_50k vs PPO_15k (+SafeFilter) | SLA İhlali (%) | +0.044 [+0.000, +0.133] | 1.00 (0.3273) | 1 | 0.200 | Hayır |
| DQN_50k vs PPO_15k (+SafeFilter) | Switch Toggle | -0.827 [-1.493, -0.293] | -2.64 (0.0144) | 0.01562 | -0.528 | Evet |
| DQN_50k vs PPO_15k (+SafeFilter) | Override (%) | -5.000 [-9.245, -1.067] | -2.32 (0.02921) | 0.1562 | -0.464 | Evet |
| DQN_50k vs A2C_50k (+SafeFilter) | Enerji Tasarrufu (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| DQN_50k vs A2C_50k (+SafeFilter) | SLA İhlali (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| DQN_50k vs A2C_50k (+SafeFilter) | Switch Toggle | +0.373 [+0.107, +0.693] | 2.42 (0.02352) | 0.02344 | 0.484 | Evet |
| DQN_50k vs A2C_50k (+SafeFilter) | Override (%) | -6.134 [-11.157, -1.400] | -2.42 (0.02368) | 0.0625 | -0.483 | Evet |

---

## 3. Fat-Tree k=6 (`fattree_k6`) — Detaylı Karşılaştırma

### A. Referans (Baseline) Yöntemler

| Politika | Ort. Güç (W) | Enerji Tasarrufu (%) | Ort. Gecikme (ms) | P95 Gecikme (ms) | SLA İhlali (%) | Switch Toggle |
|---|---:|---:|---:|---:|---:|---:|
| OSPF (ECMP) | 6761.5 | 0.00 | 1.729 | 4.565 | 18.93 | 0.00 |
| ElasticTree-Greedy (NSDI'10) | 5869.5 | 13.39 | 1.806 | 5.043 | 19.33 | 9.08 |
| Threshold | 5951.3 | 12.16 | 1.764 | 4.802 | 18.80 | 14.16 |
| Static Heuristic | 6250.7 | 7.59 | 1.843 | 4.875 | 19.13 | 81.68 |

### B. PPO vs DQN vs A2C — 15k / 30k / 50k / 100k Karar Matrisi (+ SafeFilter, Çoklu Tohum Ortalaması)

| Aday | Bileşik Skor | Tasarruf (%) [95% GA] | SLA (%) | P95 Gecikme (ms) | Toggle | Override (%) | Tohum Std (Tasarruf) | Çıkarım (ms) | Eğitim (sn) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A2C_50k ★** | 67.87 | 11.38 [10.11, 12.65] | 19.02 | 4.658 | 12.25 | 9.02 | 0.261 | 0.320 | 541.6 |
| **DQN_100k** | 50.99 | 8.92 [7.84, 10.01] | 18.98 | 4.641 | 15.71 | 15.49 | 1.732 | 0.197 | 1190.2 |
| **PPO_50k** | 45.27 | 9.22 [8.12, 10.32] | 18.98 | 4.645 | 19.47 | 17.89 | 1.337 | 0.352 | 584.8 |
| **DQN_30k** | 43.27 | 8.73 [7.72, 9.75] | 19.02 | 4.635 | 10.77 | 9.56 | 0.867 | 0.208 | 355.0 |
| **A2C_100k** | 42.27 | 10.43 [9.13, 11.71] | 19.02 | 4.635 | 18.72 | 15.49 | 0.228 | 0.377 | 1052.3 |
| **DQN_50k** | 38.30 | 8.75 [7.74, 9.73] | 19.00 | 4.639 | 13.31 | 22.34 | 0.790 | 0.227 | 607.3 |
| **A2C_30k** | 37.61 | 8.90 [7.88, 9.90] | 19.02 | 4.634 | 8.99 | 14.62 | 1.033 | 0.335 | 317.7 |
| **A2C_15k** | 31.57 | 9.10 [8.07, 10.12] | 19.02 | 4.634 | 8.39 | 22.34 | 0.963 | 0.366 | 146.2 |
| **PPO_100k** | 30.79 | 9.48 [8.38, 10.58] | 19.00 | 4.639 | 25.60 | 18.76 | 0.849 | 0.369 | 1140.5 |
| **DQN_15k** | 30.64 | 8.84 [7.82, 9.85] | 19.02 | 4.635 | 9.60 | 22.34 | 0.878 | 0.228 | 163.4 |
| **PPO_15k** | 30.29 | 8.79 [7.78, 9.82] | 19.02 | 4.635 | 9.15 | 20.58 | 0.565 | 0.430 | 156.1 |
| **PPO_30k** | 29.00 | 9.84 [8.68, 10.98] | 19.02 | 4.642 | 15.49 | 19.00 | 1.399 | 0.328 | 340.0 |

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

---

## 4. NSFNET (WAN) (`nsfnet`) — Detaylı Karşılaştırma

### A. Referans (Baseline) Yöntemler

| Politika | Ort. Güç (W) | Enerji Tasarrufu (%) | Ort. Gecikme (ms) | P95 Gecikme (ms) | SLA İhlali (%) | Switch Toggle |
|---|---:|---:|---:|---:|---:|---:|
| OSPF (ECMP) | 2106.8 | 0.00 | 14.456 | 25.492 | 18.60 | 0.00 |
| ElasticTree-Greedy (NSDI'10) | 1772.1 | 16.17 | 16.889 | 32.279 | 95.00 | 3.68 |
| Threshold | 1704.2 | 19.23 | 17.323 | 33.686 | 100.00 | 7.68 |
| Static Heuristic | 1900.0 | 9.88 | 15.555 | 28.472 | 74.73 | 33.08 |

### B. PPO vs DQN vs A2C — 15k / 30k / 50k / 100k Karar Matrisi (+ SafeFilter, Çoklu Tohum Ortalaması)

| Aday | Bileşik Skor | Tasarruf (%) [95% GA] | SLA (%) | P95 Gecikme (ms) | Toggle | Override (%) | Tohum Std (Tasarruf) | Çıkarım (ms) | Eğitim (sn) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DQN_15k ★** | 96.86 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.214 | 81.2 |
| **DQN_50k** | 96.78 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.153 | 284.6 |
| **DQN_30k** | 96.21 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.180 | 172.6 |
| **A2C_15k** | 95.68 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.384 | 77.0 |
| **A2C_50k** | 95.00 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.421 | 273.8 |
| **A2C_100k** | 94.60 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.266 | 528.2 |
| **DQN_100k** | 93.34 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.203 | 552.9 |
| **PPO_15k** | 92.82 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.04 | 0.000 | 0.357 | 81.0 |
| **A2C_30k** | 92.00 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.279 | 158.9 |
| **PPO_50k** | 87.20 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.00 | 0.000 | 0.388 | 301.2 |
| **PPO_30k** | 76.15 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.69 | 0.000 | 0.361 | 175.8 |
| **PPO_100k** | 74.94 | 0.00 [0.00, 0.00] | 18.60 | 25.492 | 0.00 | 0.47 | 0.000 | 0.415 | 590.6 |

### C. Eşleştirilmiş İstatistiksel Testler (Kazanan: `DQN_15k`)

| Karşılaştırma | Metrik | Ort. Fark [95% GA] | Paired t (p) | Wilcoxon (p) | Cohen's d | Anlamlı (p<0.05) |
|---|---|---:|---:|---:|---:|---|
| DQN_15k vs OSPF (ECMP) | Enerji Tasarrufu (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| DQN_15k vs OSPF (ECMP) | SLA İhlali (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| DQN_15k vs OSPF (ECMP) | Switch Toggle | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| DQN_15k vs OSPF (ECMP) | Override (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| DQN_15k vs ElasticTree-Greedy (NSDI'10) | Enerji Tasarrufu (%) | -16.168 [-19.174, -12.966] | -9.94 (0) | 4e-05 | -1.989 | Evet |
| DQN_15k vs ElasticTree-Greedy (NSDI'10) | SLA İhlali (%) | -76.402 [-90.602, -61.200] | -9.87 (0) | 3.2e-05 | -1.974 | Evet |
| DQN_15k vs ElasticTree-Greedy (NSDI'10) | Switch Toggle | -3.680 [-4.680, -2.760] | -7.47 (0) | 2e-05 | -1.495 | Evet |
| DQN_15k vs ElasticTree-Greedy (NSDI'10) | Override (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| DQN_15k vs PPO_15k (+SafeFilter) | Enerji Tasarrufu (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| DQN_15k vs PPO_15k (+SafeFilter) | SLA İhlali (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| DQN_15k vs PPO_15k (+SafeFilter) | Switch Toggle | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| DQN_15k vs PPO_15k (+SafeFilter) | Override (%) | -0.044 [-0.111, +0.000] | -1.44 (0.1615) | 0.5 | -0.289 | Hayır |
| DQN_15k vs A2C_15k (+SafeFilter) | Enerji Tasarrufu (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| DQN_15k vs A2C_15k (+SafeFilter) | SLA İhlali (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| DQN_15k vs A2C_15k (+SafeFilter) | Switch Toggle | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |
| DQN_15k vs A2C_15k (+SafeFilter) | Override (%) | +0.000 [+0.000, +0.000] | 0.00 (1) | 1 | 0.000 | Hayır |

---

## Üretilen 300 DPI Grafikler
- `results/figures/model_selection_step_curves.png`
- `results/figures/model_selection_scorecard.png`
- `results/figures/model_selection_pareto_all_topos.png`
