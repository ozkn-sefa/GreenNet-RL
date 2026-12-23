# `scripts/` — Eğitim, Kıyaslama ve Doğrulama Betikleri

Bu klasör, **`GreenNet-RL-Final`** paketindeki hem **orijinal üretim eğitim betiklerini** hem de **çoklu-seed `PPO vs DQN`** deney aracını içerir.

## 1. Orijinal Eğitim Betikleri (Mevcut Şampiyon Modelleri Üreten)
* **`train_cont27g_lowlat.py`** — Şampiyon **`models/cont27g_lowlat/ppo_cont27g_lowlat.zip`** modelini üreten orijinal eğitim betiği (`Fat-Tree k=6`, sürekli trafik, `use_safety_filter=False`, `PAI_CSV` yolu bu pakete göre güncellendi).
* **`train_continuous_k6_27g.py`** — Maksimum tasarruf varyantı **`models/continuous_k6_27g/ppo_cont_27g.zip`** modelini üreten orijinal eğitim betiği (`PAI_CSV` yolu güncellendi).
* **`train_and_compare_dqn_vs_ppo_k6.py`** — Önceki `DQN vs PPO` karşılaştırma betiği.
* **`unified_k6_benchmark.py`** — Birleşik `Fat-Tree k=6` kıyaslama betiği.

## 2. Çoklu-Seed Deney ve Burst Eğitim Aracı
* **`train_multiseed_compare.py`** — Aynı `Fat-Tree k=6` + `Cont-27G-LowLat` ödülüyle çoklu-seed (`ortalama ± std`) **PPO vs DQN** eğitimi, isteğe bağlı ani sıçrama eğitimi (`--burst-prob`) ve 4 senaryoda (`diurnal_27g`, `alibaba_27g`, `perm_diurnal`, `hotspot_alibaba`) otomatik değerlendirme.

```bash
# Hızlı doğrulama (smoke)
python scripts/train_multiseed_compare.py --algos PPO DQN --seeds 42 --timesteps 256 --smoke

# Tam 3-seed PPO vs DQN karşılaştırması
python scripts/train_multiseed_compare.py --algos PPO DQN --seeds 42 101 202 --timesteps 48000

# Ani sıçramalara karşı burst'lü saf RL eğitimi
python scripts/train_multiseed_compare.py --algos PPO --seeds 42 101 202 --timesteps 48000 --burst-prob 0.12
```

## 3. Gerçek Veri Doğrulaması
* **`verify_real_trace_final.py`** — `data/alibaba/pai_job_no_estimate_100K.csv` (`100.000` gerçek iş) üzerinde kronolojik embargo bölmeli (`%70` train / `%15` val / `%15` görülmemiş test) doğrulamayı çalıştırır.
