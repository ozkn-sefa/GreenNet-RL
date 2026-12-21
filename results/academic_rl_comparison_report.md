# GreenNet-RL — Akademik Çoklu-RL ve Veri Merkezi Literatür Karşılaştırma Raporu

**Oluşturulma Zamanı (UTC):** `2026-12-21T14:49:40.253646+00:00`  
**Topoloji & Veri Hattı:** Fat-Tree $k=4$ (`hybrid_dc`, sızıntısız kronolojik embargo bölmesi)  
**Eşit Eğitim Bütçesi:** Her RL algoritması için `50,000` adım (`eval_freq=10,000`, `train_seed=42`)  
**Görülmemiş Test Protokolü:** `5` ayrık test tohumu (`[70101, 70202, 70303, 70404, 70505]`) × `5` kalibre trafik rejimi × `60` adım (`25` epizot / politika)  
**`sb3_contrib` / MaskablePPO Durumu:** `Kurulu değil (atlandı, yeni bağımlılık kurulmadı)`

---

## 1. Eğitim Özeti (Eşit Adım Bütçesi)

| Algoritma | Hedef Adım | Gerçekleşen Adım | En İyi Val Adımı | Eğitim Süresi (sn) | Artefakt Yolu |
|---|---:|---:|---:|---:|---|
| **PPO** | 50,000 | 50,176 | 20,000 | 347.3 | `artifacts\academic_benchmark\ppo\ppo_best.zip` |
| **DQN** | 50,000 | 50,000 | 30,000 | 349.0 | `artifacts\academic_benchmark\dqn\dqn_best.zip` |
| **A2C** | 50,000 | 50,016 | 50,000 | 351.2 | `artifacts\academic_benchmark\a2c\a2c_best.zip` |

---

## 2. Görülmemiş Test Kümesi Genel Karşılaştırma Tablosu (25 Epizot, %95 Bootstrap GA)

| Politika | Ort. Güç (W) | Enerji Tasarrufu (%) [95% GA] | Ort. Gecikme (ms) | P95 Gecikme (ms) | Paket Kaybı (%) | SLA İhlali (%) | Switch Toggle | SafeFilter Override (%) | Ort. Epizot Ödülü |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **OSPF (ECMP)** | 2986.1 | 0.00 [0.00, 0.00] | 2.222 | 6.768 | 3.674 | 16.47 | 0.00 | 0.00 | -1411.6 |
| **ElasticTree-Greedy (NSDI'10)** | 2660.1 | 11.07 [8.91, 13.13] | 2.280 | 6.866 | 3.685 | 16.80 | 4.44 | 0.00 | -400.6 |
| Threshold | 2599.0 | 13.04 [11.93, 14.08] | 2.489 | 7.496 | 4.175 | 17.93 | 6.76 | 0.00 | -425.7 |
| Static Heuristic | 2786.1 | 6.73 [5.72, 7.80] | 2.356 | 7.035 | 3.897 | 17.20 | 33.40 | 0.00 | -961.0 |
| PPO (Raw) | 2589.9 | 13.33 [12.42, 14.20] | 2.701 | 8.415 | 4.731 | 18.60 | 14.68 | 0.00 | -600.6 |
| PPO + SafeFilter | 2656.5 | 11.20 [8.99, 13.31] | 2.296 | 7.177 | 3.737 | 16.93 | 7.68 | 19.93 | -395.7 |
| DQN (Raw) | 2616.7 | 12.48 [10.85, 14.01] | 2.498 | 7.768 | 4.313 | 18.40 | 9.84 | 0.00 | -480.8 |
| DQN + SafeFilter | 2656.4 | 11.20 [8.99, 13.31] | 2.296 | 7.178 | 3.737 | 16.93 | 7.20 | 10.87 | -393.6 |
| A2C (Raw) | 2565.0 | 14.12 [13.87, 14.36] | 2.950 | 9.123 | 5.365 | 19.00 | 5.16 | 0.00 | -734.7 |
| **A2C + SafeFilter** | 2656.4 | 11.20 [8.99, 13.31] | 2.293 | 7.186 | 3.737 | 16.93 | 6.00 | 23.27 | -393.0 |

> **Not:** Güç, uyku ve IEEE 802.3az EEE/LPI enerji değerleri analitik simülasyon modelinden elde edilmiştir; fiziksel donanım ölçümü değildir.

---

## 3. Trafik Rejimlerine Göre Kırılım (Kalibrasyon & Stres Analizi)

| Rejim | OSPF Maks. Hat Kullanımı (%) | OSPF SLA (%) | ElasticTree Tasarruf / SLA (%) | A2C + SafeFilter Tasarruf / SLA (%) | Threshold Tasarruf / SLA (%) |
|---|---:|---:|---:|---:|---:|
| `Burst_HybridDC` | 268.4% | 80.67% | 0.40% / 81.67% | 0.30% / 81.67% | 7.63% / 86.67% |
| `Heavy_DataMining` | 100.5% | 1.67% | 13.27% / 2.00% | 13.34% / 2.67% | 14.24% / 2.67% |
| `High_SubSaturation` | 54.4% | 0.00% | 13.95% / 0.00% | 14.18% / 0.00% | 14.48% / 0.00% |
| `Low_WebSearch` | 43.8% | 0.00% | 14.00% / 0.00% | 14.24% / 0.00% | 14.48% / 0.00% |
| `Normal_HybridDC` | 61.0% | 0.00% | 13.74% / 0.33% | 13.95% / 0.33% | 14.38% / 0.33% |

---

## 4. Eşleştirilmiş İstatistiksel Testler (`A2C + SafeFilter` vs `OSPF` ve `ElasticTree-Greedy`)

| Karşılaştırma | Metrik | Ort. Fark (Aday − Referans) [95% GA] | Paired t (p) | Wilcoxon (p) | Cohen's d | Anlamlılık (p<0.05) |
|---|---|---:|---:|---:|---:|---|
| vs OSPF (ECMP) | Enerji Tasarrufu (%) | +11.201 [+8.986, +13.308] | 10.03 (0) | 2.7e-05 | 2.006 | Evet (t & W) |
| vs OSPF (ECMP) | SLA İhlali (%) | +0.466 [+0.133, +0.867] | 2.28 (0.03168) | 0.0625 | 0.456 | Evet (t) |
| vs OSPF (ECMP) | Ort. Gecikme (ms) | +0.071 [+0.045, +0.103] | 4.61 (0.000113) | 0 | 0.921 | Evet (t & W) |
| vs OSPF (ECMP) | Paket Kaybı (%) | +0.062 [+0.004, +0.147] | 1.62 (0.1187) | 0.0625 | 0.324 | Hayır |
| vs OSPF (ECMP) | Switch Toggle | +6.000 [+4.240, +8.161] | 5.86 (5e-06) | 2.4e-05 | 1.173 | Evet (t & W) |
| vs OSPF (ECMP) | Epizot Ödülü | +1018.675 [+814.535, +1210.389] | 9.85 (0) | 0 | 1.970 | Evet (t & W) |
| vs ElasticTree-Greedy | Enerji Tasarrufu (%) | +0.129 [+0.055, +0.200] | 3.38 (0.002462) | 0.009904 | 0.676 | Evet (t & W) |
| vs ElasticTree-Greedy | SLA İhlali (%) | +0.132 [-0.134, +0.398] | 1.00 (0.3295) | 0.875 | 0.199 | Hayır |
| vs ElasticTree-Greedy | Ort. Gecikme (ms) | +0.013 [+0.000, +0.030] | 1.66 (0.1097) | 0.09 | 0.332 | Hayır |
| vs ElasticTree-Greedy | Paket Kaybı (%) | +0.051 [-0.003, +0.127] | 1.43 (0.1657) | 0.25 | 0.286 | Hayır |
| vs ElasticTree-Greedy | Switch Toggle | +1.560 [+0.279, +3.040] | 2.14 (0.04312) | 0.02393 | 0.427 | Evet (t & W) |
| vs ElasticTree-Greedy | Epizot Ödülü | +7.598 [-5.004, +18.083] | 1.24 (0.2254) | 0.02619 | 0.249 | Evet (W) |

---

## 5. Literatür Konumlandırması ve Dürüst Tartışma

Bu deney, veri merkezi ağlarında enerji orantılılığı (Barroso & Hölzle, *IEEE Computer*, 2007) ve fiziksel katman düşük güç bekleme standardı (**IEEE 802.3az EEE/LPI**) temelinde, gerçekçi ağır kuyruklu iş yükleri (**DCTCP** — Alizadeh et al., *ACM SIGCOMM*, 2010; **VL2** — Greenberg et al., *ACM SIGCOMM*, 2009; **Meta/Facebook DCN** — Roy et al., *ACM SIGCOMM*, 2015) altında yürütülmüştür.

### Literatür Sezgisel Yöntemleriyle Kıyaslama
- **ElasticTree-Greedy (Heller et al., *USENIX NSDI*, 2010):** Yalnızca geçmiş `t-1` bağlantı kullanımlarını kullanarak hedef doluluk (%75) + %15 güvenlik payı + asimetrik histerezis/dwell korumasıyla minimum aktif omurga kümesini seçen güçlü bir nedensel literatür referansıdır.
- **GreenNet-RL (RL + Nedensel SafeFilter):** Eşit `50.000` adımlık bütçe altında PPO, DQN ve A2C ajanları doğrudan çok amaçlı ödül (enerji, gecikme, paket kaybı, uyanma/flapping) üzerinden eğitilmiştir. Nedensel `SafeFilter` katmanı, özellikle ham (Raw) RL politikalarının aşırı agresif uyutma eğilimini frenleyerek SLA ihlalini OSPF tabanına yakın tutar.
- **Dürüst Sınırlılıklar ve Ödünleşimler:**
  1. `ElasticTree-Greedy` gibi iyi ayarlanmış analitik bir nedensel sezgisel, yüksek kararlılık (düşük `switch_toggles`) ile çok rekabetçi bir referans oluşturur; RL politikalarının açık ara fark yaratabilmesi için ham politikada flapping cezasının ve eğitim ufkunun dikkatli ayarlanması gerekir.
  2. Ağır kuyruklu `Heavy_DataMining` ve `Burst_HybridDC` senaryolarında anlık trafik patlamaları tüm yöntemlerde (OSPF dâhil) kuyruk gecikmesini artırır; bu rejimlerde `SafeFilter` müdahalesi kritik önem taşır.
  3. Tüm enerji/EEE/uyanma değerleri analitik simülasyon modeline dayanır ve mevcut çoklu-RL karşılaştırması Fat-Tree $k=4$ üzerinde tek eğitim tohumu (`seed=42`) ile yürütülmüştür; çoklu eğitim tohumu ve $k=6$ ölçeklemesi gelecek çalışma kapsamındadır.

## 6. Üretilen Yayın Grafikleri (300 DPI)
- `results/figures/academic_rl_algorithms_comparison.png`
- `results/figures/academic_literature_pareto.png`
