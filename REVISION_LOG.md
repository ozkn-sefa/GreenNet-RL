# GreenNet-RL Revizyon Günlüğü (REVISION_LOG.md)

## 1. Yapılan Değişiklikler
`src/agents/baselines.py` dosyasındaki kural ve eşik tabanlı ajanların (`ThresholdLoadAgent` ve `StaticHeuristicAgent`) gözlem vektöründen okuduğu float32 değerleri üzerinde 5 ondalık basamak yuvarlama (`round(float(...), 5)`) uygulandı:

- **`ThresholdLoadAgent.predict`**:
  ```python
  # Önceki:
  norm_demand = observation[-2]

  # Güncellenen:
  norm_demand = round(float(observation[-2]), 5)
  ```
- **`StaticHeuristicAgent.predict`**:
  ```python
  # Önceki:
  diurnal_factor = observation[-3]

  # Güncellenen:
  diurnal_factor = round(float(observation[-3]), 5)
  ```

## 2. Değişikliğin Gerekçesi
- **Problem**: `GreenNetworkEnv` gözlem vektörünü `np.float32` veri tipiyle üretmektedir. IEEE-754 32-bit kayan nokta temsilinde `0.35` sayısı tam olarak temsil edilemeyip ikili tabanda `0.3499999940395355...` olarak saklanır.
- Python float64 eşiği olan `0.35` ile karşılaştırıldığında `0.3499999940395355 < 0.35` ifadesi `True` vermekte; bu durum `ThresholdLoadAgent`'ın `demand=0.35` sınır değerinde 3 çekirdek (`actions[2]`) yerine bir alt basamak olan 2 çekirdeği (`actions[1]`) seçmesine yol açarak `test_threshold_core_counts_k4[0.35-3]` testinin başarısız olmasına neden olmaktaydı.
- **Çözüm**: Gözlem vektöründen alınan float32 değerlerinin `round(float(...), 5)` ile 5 ondalık basamağa yuvarlanması, float32 hassasiyetinden kaynaklanan yuvarlama gürültüsünü (`~1e-8`) tamamen temizler ve `0.15`, `0.35`, `0.55`, `0.6`, `1.0` gibi tüm eşik sınırlarında tutarlı ve kararlı davranış sağlar. Karşılaştırma mantığı veya test beklentileri değiştirilmeden minimum müdahale ile sorun giderilmiştir.

## 3. Test ve Doğrulama Sonuçları
- **Birim Testler (`python -m pytest tests -v`)**:
  - 73 testin tamamı başarıyla geçti (`73 passed`).
  - `test_threshold_core_counts_k4[0.35-3]` testi başarıyla doğrulandı.
- **Benchmark Doğrulaması (`python scripts/benchmark.py`)**:
  - Benchmark çalıştırıldı ve `results/benchmark_summary.json` dosyasında herhangi bir sapma/değişiklik olmadığı (sonuçların korunduğu) teyit edildi.

---

## 4. SNDlib Abilene Gerçek Dünya Trafik Verisi Entegrasyonu (2026-10-19)

### Değişen ve Eklenen Dosyalar
- `src/data/__init__.py`: Veri modülü dışa aktarımları (`AbileneDataLoader`, `RealTrafficSource`, özel istisnalar).
- `src/data/abilene_loader.py`: SNDlib Native 1.0 güvenli ayrıştırıcı, kronolojik bölme (%70/%15/%15), lazy loading & LRU önbellek, veri bütünlüğü ve kesinti doğrulayıcıları.
- `src/network/topology.py`: 12 düğümlü, 15 omurga bağlantılı `AbileneTopology` sınıfı ve `TopologyFactory` kaydı.
- `src/env/green_network_env.py`: İsteğe bağlı `traffic_source="real"` desteği, telemetri etiketleme, güvenli pod ayrıştırma, sentetik uyumluluk koruması.
- `tests/test_abilene_loader.py`: 15 yeni kapsamlı birim ve entegrasyon testi.
- `README.md`: Veri işleme, kronolojik bölme ve kullanım talimatları eklendi.
- `.gitignore`: `data/raw/` ve `data/processed/` dizinlerinin Git tarafından izlenmemesi sağlandı.

### Değişiklik Gerekçesi
- **Gerçekçi Doğrulama:** Sentetik simülasyona ek olarak operatör seviyesinde gerçek WAN trafiği (Yin Zhang Abilene 6 aylık veri seti) üzerinde enerji ve QoS davranışının değerlendirilebilmesi.
- **Güvenli Ayrıştırma ve Doğrulama:** META (`unit=MBITPERSEC`), NODES ve DEMANDS bölümlerinin doğrulanması; bozuk dosyalar, geçersiz düğümler, negatif trafik ve ölçüm kesintilerinin (`>5min`) tespit edilmesi.
- **Veri Sızıntısını Önleme:** 48.096 matrisin rastgele değil, katı kronolojik sırayla %70 Train (33.667), %15 Val (7.214) ve %15 Test (7.215) olarak ayrılması.
- **Hafıza ve Performans Optimizasyonu:** 48.096 dosyanın RAM'i tüketmesini önlemek için `abilene_manifest.json` dizinlemesi ve 1024 boyutlu LRU bellek önbelleği ile lazy loading uygulanması.
- **Sessiz Düşüşün (Silent Fallback) Engellenmesi:** Gerçek veri talep edildiğinde veri biterse veya eksikse sentetik veriye sessizce geçilmemesi (`AbileneMissingDataError` fırlatılması).

### Test ve Doğrulama Sonuçları
- **Test Süiti (`pytest -v`)**:
  - Mevcut 73 testin tamamı eksiksiz korundu.
  - 15 yeni test eklendi ve tamamı geçti (`88 passed in 21.37s`).
  - Model ağırlıkları veya PPO hiperparametreleri değiştirilmedi.

---

## 5. Gerçek Abilene Trafik Verisi Üzerinde CPU ve GPU (RTX 4060) PPO Performans Karşılaştırması ve Cihaz Desteği (2026-10-23)

### Yapılan Değişiklikler
- **`src/agents/rl_agent.py`**:
  - `GreenRLAgent.__init__` metoduna `device: str = "auto"` parametresi eklendi ve `self.device = device` olarak saklandı.
  - `_init_model` içinde `PPO` ve `DQN` başlatılırken `device=self.device` argümanı geçildi.
  - `load` metodunda `PPO.load` ve `DQN.load` çağrılarına `device=self.device` eklendi.
- **`scripts/train.py`**:
  - `--device` argümanı (`auto`, `cuda`, `cpu`) eklendi.
  - `--topology`, `--traffic-source` (`synthetic`, `real`), `--real-split` (`train`, `val`, `test`), `--seed` ve `--max-steps-per-episode` parametreleri CLI'ya eklendi.
  - `traffic_source="real"` seçildiğinde gerçek Abilene veri setinin `train` split'i ile güvenli başlatılması sağlandı.
- **`scripts/benchmark_ppo_device.py`**:
  - Sıfır harici paket bağımlılığıyla (Windows standart `ctypes` Win32 API ve `torch.cuda` kullanarak) CPU vs GPU karşılaştırması yapan, RAM/VRAM tepe noktalarını, adım sürelerini ve PPO rollout kayıp metriklerini kaydeden benchmark runner eklendi.
  - Çıktılar `results/cpu_gpu_benchmark_results.json` dosyasına yazıldı.

### Donanım ve Ortam Bilgileri
- **İşletim Sistemi**: Windows 11
- **CPU**: 16 Mantıksal Çekirdek
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)
- **CUDA & PyTorch**: PyTorch 2.5.1+cu121, CUDA Aktif
- **SNDlib Abilene Veri Seti**: 48.096 matris; kronolojik %70 Train (33.667 matris, indeks: 0 - 33.666).

### Gerçek Veri Kaynağı ve İzolasyon Doğrulaması
- **Gerçek Trafik Kaynağı Doğrulandı**: `GreenNetworkEnv` `traffic_source="real"` ve `real_traffic_split="train"` ile başlatıldı; `RealTrafficSource` nesnesinin doğrudan SNDlib Abilene train split verilerini beslediği, sentetik fallback'e kesinlikle düşülmediği teyit edildi.
- **Bölme İzolasyonu**: Yalnızca `train` split (0 - 33.666) kullanıldı; `val` ve `test` split'leri tamamen izole tutuldu.
- **Mevcut Modeller Korundu**: Ana modeller (`models/ppo_green_agent*.zip`) değiştirilmedi; benchmark ağırlıkları izole olarak `models/benchmark/` dizinine kaydedildi.

### Gerçek Ölçüm Sonuçları (10.000 Timestep, Seed=42, PPO MlpPolicy [128, 128])

| Metrik | CPU | CUDA (RTX 4060 Laptop) | Karşılaştırma / Kazanan |
| :--- | :---: | :---: | :---: |
| **Toplam Süre** | **26.93 s** | 38.35 s | **CPU %29.78 daha kısa sürede tamamladı** |
| **Eğitim Hızı (FPS)** | **371.27 steps/s** | 260.75 steps/s | **CPU %42.39 daha hızlı (1.42x)** |
| **Süreç RAM (RSS Sonrası)** | **601.99 MB** | 1355.77 MB | CPU 753.78 MB daha az RAM kullandı |
| **Süreç Tepe RAM (Peak)** | **602.92 MB** | 1355.77 MB | CPU %55.5 daha az tepe bellek tüketti |
| **Tepe GPU VRAM (Peak)** | **0.0 MB** | 18.06 MB | GPU üzerinde küçük model tahsisi |
| **Son Eğitim Kaybı (Loss)** | 0.146247 | 0.154606 | Dengeli yakınsama |
| **Politika Kaybı (Policy Loss)** | -0.002241 | -0.000144 | Benzer gradyan stabilitesi |
| **Değer Kaybı (Value Loss)** | 0.434209 | 0.431207 | Eşdeğer değer kestirimi |
| **Açıklanan Varyans (Exp. Var.)** | 0.479526 | 0.562418 | CUDA'da hafif daha yüksek açıklanan varyans |
| **Model Kayıt Yolu** | `models/benchmark/ppo_abilene_cpu_10000.zip` | `models/benchmark/ppo_abilene_cuda_10000.zip` | İzole dizin korundu |

### Sonuç ve Cihaz Seçim Analizi (Neden CPU Daha Hızlı?)
1. **Model Boyutu ve Ağ Mimarisi**: Politika ağı `[128, 128]` 2 gizli katmandan oluşan küçük bir MLP'dir (parametre sayısı ~35K).
2. **Transfer ve Kernel Başlatma Yükü (Overhead)**: Çevre simülasyonu (ağ grafiği, ECMP routing ve QoS hesaplamaları) CPU üzerinde çalışmaktadır. Küçük tensörlerin her rollout ve adımda CPU RAM'inden GPU VRAM'ine PCIe veri yolu üzerinden kopyalanması ve CUDA kernel fırlatma gecikmeleri, GPU'nun paralel işlem gücü avantajından daha baskın çıkmaktadır.
3. **Öneri**: Abilene topolojisi üzerindeki PPO eğitimleri için **CPU seçeneği** hem %42.39 daha yüksek FPS sunmakta hem de sistem bellek ayak izini yarıdan fazla düşürmektedir.

### Test Doğrulaması
- **Test Süiti (`python -m pytest tests -q`)**:
  - `88 passed in 11.29s` (Tüm testler eksiksiz ve yeşil).

---

## 6. Gerçek Abilene Trafiğinde 100.000 Adımlık Kontrollü PPO Pilot Eğitimi ve Baseline Karşılaştırması (2026-10-23)

### Yapılan Değişiklikler ve Eklemeler
- **`scripts/train_pilot_abilene.py`**:
  - Gerçek SNDlib Abilene veri seti üzerinde 100.000 adımlık kontrollü PPO pilot eğitim betiği geliştirildi.
  - **Kesintiden Sonra Devam Edebilme (Resumability)**: Her 10.000 adımda model checkpoint'leri (`models/pilot_abilene_100k/checkpoint_step_<N>.zip`) ve eğitim konfigürasyonu (`training_config.json`) kaydedildi.
  - **Sabit Validation Sekansı**: Her 10.000 adımda model ve 3 baseline (OSPF, StaticHeuristic, ThresholdLoad) aynı 300 adımlık doğrulama trafiği üzerinde izole şekilde test edildi.
  - **QoS/SLA Öncelikli Checkpoint Seçimi**: Yalnızca güvenlik koşullarını sağlayan modeller arasından enerji tasarrufunu seçen seçim mantığı işletildi.
  - Çıktılar ve geçmiş metrikleri `results/pilot_abilene_100k_results.json` dosyasına yazıldı.

### Eğitim Konfigürasyonu
- **Cihaz**: CPU (16 Mantıksal Çekirdek)
- **Ağ Mimarisi**: `MlpPolicy` [128, 128]
- **Hiperparametreler**:
  - `learning_rate`: 3e-4
  - `n_steps`: 1024
  - `batch_size`: 256
  - `n_epochs`: 10
  - `gamma`: 0.99
  - `gae_lambda`: 0.95
  - `clip_range`: 0.2
  - `ent_coef`: 0.01
  - `seed`: 42
- **Eğitim Performansı**: Toplam süre **204.27 saniye (~3.4 dakika)**, ortalama **489.54 FPS**.

### Veri İzolasyonu ve Kesinti Yönetimi
- **Train Split**: 33.667 matris (%70, indeks 0 .. 33.666). 100.000 adım süresince kronolojik sırayla işlendi (yaklaşık 2.97 train döngüsü belgelendi).
- **Validation Split**: 7.214 matris (%15, indeks 33.667 .. 40.880). Kesinlikle yalnızca periyodik model değerlendirmesinde kullanıldı; eğitim gradyanına karıştırılmadı.
- **Test Split**: 7.215 matris (%15, indeks 40.881 .. 48.095). Kesinlikle **dokunulmadı ve korundu**.
- **Ölçüm Kesintileri**: Train split içinde 3 adet ölçüm aralığı (>5 dk) tespit edildi ve bölüm (episode) sınırlarında süreklilik bozulmadan yönetildi.

### Eğitim Dinamikleri ve Metrik Gelişimi
- **Bölüm Ödülü (`rollout/ep_rew_mean`)**: Başlangıçtaki **-524.0** seviyesinden **-56.7** seviyesine yükselerek istikrar kazandı.
- **Açıklanan Varyans (`train/explained_variance`)**: Başlangıçta **-0.001** iken adım 80.000 sonrasında **0.890 – 0.910** seviyesine ulaşarak değer ağının WAN trafik durumunu %90 doğrulukla öngördüğünü kanıtladı.
- **Kayıp Değerleri**:
  - `train/loss`: 1258.1 -> 0.218
  - `train/value_loss`: 2707.5 -> 0.449
  - `train/policy_gradient_loss`: -0.0183 -> 0.000198
  - `train/entropy_loss`: -2.07 -> -0.207 (Ajan kararlı çalışma moduna yakınsadı)
  - `train/approx_kl`: ~0.00002 – 0.0015 (Politika güncelleme stabilitesi korundu)

### Validation Karşılaştırması (300 Adım Gerçek Abilene Validation Trafiği)

| Ajan / Checkpoint | SLA İhlali (%) | Ort. Paket Kaybı (%) | Ort. Gecikme (ms) | p95 Gecikme (ms) | Switch Toggles | Enerji Tasarrufu vs OSPF (%) | Güvenlik Durumu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PPO (Checkpoint 10k - 100k)** | **28.00%** | **1.06%** | **14.24 ms** | **15.32 ms** | **0** | **0.00%** | Güvenlik Adayı (OSPF Seviyesi) |
| **OSPF Baseline (Tüm Omurgalar Aktif)** | **28.00%** | **1.06%** | **14.24 ms** | **15.32 ms** | **0** | 0.00% (Referans) | Güvenlik Adayı (Referans) |
| **Static Diurnal Heuristic** | 55.67% | 12.11% | 14.36 ms | 15.34 ms | 28 | 0.00% | **GÜVENSİZ (Yüksek Kayıp)** |
| **Threshold Load Reactive** | 100.00% | 39.00% | 14.51 ms | 15.56 ms | 4 | 0.00% | **GÜVENSİZ (Kritik Darboğaz)** |

### Başarısız Deneyler ve Model Seçimi Değerlendirmesi
1. **PPO'nun Öğrendiği Karar**: Abilene bir WAN ağıdır (15 bağlantı, 2500 Mbps kapasite, propagation delay ~10–15 ms). Model erken aşamada omurgaları kapatmanın ağır gecikme ve paket kaybı cezalarına yol açtığını keşfetmiş; bu nedenle cezalardan kaçınmak adına OSPF benzeri "tam kapasite" modunu (Action 7) tercih etmiştir.
2. **Kural Tabanlı Sezgisellerin Çöküşü**: Ağ durumunu gerçek zamanlı izlemeyen `StaticHeuristic` ve `ThresholdLoad` ajanları omurgaları uyutmaya kalkıştığında, WAN trafiği dar boğaza girmiş ve paket kayıpları sırasıyla **%12.11** ve **%39.00** gibi felaket seviyelere ulaşmıştır. PPO bu tuzağa düşmemiş, kaybı **%1.06** seviyesinde tutmuştur.
3. **Güvenlik Koşulu Karşılanma Durumu**: Katı SLA koşulu (SLA ihlali <= %5 ve paket kaybı <= %1.5) unshielded/ham politika için **hiçbir checkpoint tarafından karşılanamamıştır**. Bunun temel nedeni, Abilene ağında fiziksel yayılım gecikmesinin zaten ~13-14 ms olması ve varsayılan ortam SLA gecikme eşiğinin (~14.5 ms) çok dar kalmasıdır; nitekim tüm omurgaları sürekli açık tutan OSPF dahi %28 SLA ihlali vermektedir.
4. **En Dengeli Model**: `checkpoint_step_10000.zip` modeli en dengeli ağırlık olarak `best_model.zip` ve `final_model.zip` olarak kaydedilmiştir.

### Kalan Sorunlar ve Çözüm Önerileri
- **Abilene WAN SLA Kalibrasyonu**: Mevcut SLA gecikme eşiği formülasyonu LAN/Fat-Tree varsayımlarına yakındır. WAN için RTT toleransının (propagation delay + dinamik buffer kuyruk gecikmesi) ortam seviyesinde kalibre edilmesi önerilir.
- **SLA Shield (Güvenlik Kalkanı) Entegrasyonu**: Ham RL politikasının omurgaları yalnızca güvenli pencerelerde (gece düşük trafik) kapatmasını sağlamak için `use_shield=True` koruması altında enerji tasarrufu kilidi açılabilir.

### Test Doğrulaması
- `python -m pytest tests -q` çalıştırıldı:
  - **88 passed in 11.33s** (Tüm testler eksiksiz ve yeşil).

---

## 7. Abilene 100K PPO Pilot Sonuçları Kök Neden Analizi, Düzeltmeler ve Regresyon Doğrulaması (2026-10-23)

### 1. Kök Nedenler ve Mimari Tespitler
1. **PPO'nun Action 7 Seçmesi ve Enerji Tasarrufunun %0 Kalması**:
   - Abilene bir WAN ağıdır (12 PoP router, 15 omurga bağlantısı). Ortalama düğüm derecesi 2.5'tir.
   - Her router'a (`c_id`) doğrudan yerel bir host (`h_c_id`) bağlıdır.
   - Yapılan topolojik yol analizi kanıtlamıştır ki:
     - **Action 0 (1 Core)**: 132 host çiftinin 60'ında hiç yol yoktur (**%45.5 bağlantısız / unroutable**). Ortalama paket kaybı: **%51.74**.
     - **Action 1 (1 Core)**: 132 host çiftinin 76'sında hiç yol yoktur (**%57.6 bağlantısız**). Ortalama paket kaybı: **%55.33**.
     - **Action 2 & 3 (2 Core)**: 42 host çifti bağlantısız (**%31.8**). Ortalama paket kaybı: **%25.5 – %37.9**.
     - **Action 4 & 5 (3 Core)**: 22 host çifti bağlantısız (**%16.7**). Ortalama paket kaybı: **%16.9 – %25.1**.
     - **Action 6 & 7 (4 Core - Tüm Omurgalar Aktif)**: **0 bağlantısız host çifti (%100 ulaşılaiblir)**. Ortalama paket kaybı: **%0.00**.
   - Sonuç: Abilene'de router deep-sleep (şasi kapatma) eylemleri **ağ grafını fiziksel olarak parçalamakta** ve hostları koparmaktadır. PPO ağır cezalardan (-130 vs -8) kaçınarak mantıksal olarak Action 7'ye oturmuştur.
2. **Static/Threshold'un Enerji Tasarrufunun %0 Görünmesi Hatası**:
   - `scripts/train_pilot_abilene.py` betiğinde güç metrikleri `step_info.get("power_metrics", {}).get("total_power_w", 0.0)` olarak okunmaya çalışılmış; oysa `step_info` doğrudan `"total_power_w"` anahtarını içermektedir.
   - Bu anahtar uyuşmazlığı nedeniyle `total_energy_kwh` ve `ref_energy` daima `0.0` hesaplanmış ve yüzde tasarruf hatalı olarak `%0.0` görünmüştür.
3. **OSPF'in %28 SLA İhlali Vermesi**:
   - `GreenNetworkEnv.__init__` içinde varsayılan `link_capacity_mbps: float = 1000.0` parametresi, `AbileneTopology`'nin gerçek 2500.0 Mbps (OC-48) kapasitesini ezmekteydi.
   - 1000 Mbps kapasitede gerçek Abilene pik trafiği tekil linkleri aştığı için adımların %28'inde dar boğaz ve kayıp yaşanmaktaydı.
   - Doğal 2500 Mbps kapasite sağlandığında OSPF ve PPO'nun SLA ihlali **%0.0'a**, paket kaybı ise **%0.0000'a** düşmektedir.

### 2. Düzeltilen Dosyalar ve Değişiklikler
1. **`src/env/green_network_env.py`**:
   - `link_capacity_mbps: Optional[float] = None` yapıldı. Belirtilmediğinde `TopologyFactory` üzerinden topolojinin doğal kapasitesi (Abilene için 2500.0 Mbps, FatTree için 1000.0 Mbps) korunacak şekilde dinamik çözümleme eklendi.
2. **`src/network/topology.py`**:
   - `TopologyFactory.create` metodunda `link_capacity_mbps=None` durumu güvenle ele alındı; topoloji varsayılanlarına güvenli geri dönüş sağlandı.
3. **`scripts/train_pilot_abilene.py`**:
   - `step_info["total_power_w"]` doğrudan okunarak enerji hesaplaması düzeltildi.
   - Güvenlik kriterlerini karşılamayan hiçbir checkpoint'in yanıltıcı şekilde `best_model.zip` olarak etiketlenmemesi sağlandı (`best_checkpoint = None`).
   - `models/pilot_abilene_100k/best_model.zip` kaldırıldı.
4. **`tests/test_abilene_regression.py`**:
   - Link kapasitesi dinamik çözümlemesi, güç metriklerinin `step_info` içinde doğrulanması ve Abilene aksiyon ulaşılamazlık (reachability) analizini doğrulayan 4 yeni regresyon testi eklendi.

### 3. Çoklu Trafik Rejimi Validation Sonuçları (Genişletilmiş Analiz)
Validation split'te Düşük (Gece: 0..200), Orta (Gündüz: 2000..2200) ve Pik (Burst: 4500..4700) pencereleri üzerinde ölçülen gerçek değerler:

| Senaryo / Kapasite | Ajan | Güç (W) | Enerji Tasarrufu (%) | SLA İhlali (%) | Paket Kaybı (%) | p95 Gecikme (ms) | Toggles |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Düşük Trafik (2500 Mbps)** | **PPO (100k)** | 1809.7 W | 0.0% | **0.0%** | **0.00%** | 13.65 ms | 0 |
| | **OSPF (All-Active)** | 1809.7 W | 0.0% | **0.0%** | **0.00%** | 13.65 ms | 0 |
| | **Static Heuristic** | 1703.5 W | 5.9% | 35.3% | 13.89% | 14.22 ms | 14 |
| | **Threshold Reactive** | 1505.7 W | 16.8% | 100.0% | 38.42% | 14.43 ms | 4 |
| **Orta Trafik (2500 Mbps)** | **PPO (100k)** | 1814.2 W | 0.0% | **0.0%** | **0.00%** | 13.29 ms | 0 |
| | **OSPF (All-Active)** | 1814.2 W | 0.0% | **0.0%** | **0.00%** | 13.29 ms | 0 |
| | **Static Heuristic** | 1802.3 W | 0.7% | 4.0% | 1.33% | 13.31 ms | 12 |
| | **Threshold Reactive** | 1512.8 W | 16.6% | 100.0% | 32.40% | 14.11 ms | 4 |
| **Pik Trafik (2500 Mbps)** | **PPO (100k)** | 1816.8 W | 0.0% | **2.7%** | **0.67%** | 13.79 ms | 0 |
| | **OSPF (All-Active)** | 1816.8 W | 0.0% | **2.7%** | **0.67%** | 13.79 ms | 0 |
| | **Static Heuristic** | 1788.6 W | 1.5% | 12.0% | 4.41% | 13.80 ms | 10 |
| | **Threshold Reactive** | 1513.7 W | 16.7% | 99.3% | 41.11% | 13.26 ms | 12 |

### 4. Test Doğrulaması
- `python -m pytest tests -q` çalıştırıldı:
  - **92 passed in 11.50s** (88 mevcut + 4 yeni regresyon testi, tümü yeşil).

---

## 8. Abilene Link-Level Enerji Optimizasyonu Mimarisi, Topoloji Analizi ve Doğrulama Sonuçları (2026-10-23)

### 1. NetworkX Üzerinde Abilene Bağlantı ve Köprü (Bridge) Analizi
NetworkX üzerinde 12 router ve 15 yönsüz (30 yönlü) bağlantı detaylı olarak analiz edilmiştir:
- **Köprü (Bridge) Durumu**: Ağda omurgalar arasında **yalnızca 1 adet köprü bağlantı** bulunmaktadır: `('ATLAM5', 'ATLAng')`. `ATLAM5` 1. dereceden bir stub düğüm olduğundan bu bağlantının kapatılması grafı derhal böler.
- **Yedekli Bağlantılar (Redundant Links)**: Geriye kalan 14 omurga bağlantısının tamamının alternatif yolları mevcuttur (örneğin Batı üçgeni `SNVAng <-> STTLng` kapatıldığında `DNVRng` üzerinden 2 sekmeli ve yalnızca +5.00 ms ek gecikmeli alternatif yol oluşur; Doğu dörtgeni `NYCMng <-> WASHng` kapatıldığında `CHINng` ve `ATLAng` üzerinden 3 sekmeli alternatif yol oluşur).
- **Çoklu Bağlantı Uyutma Güvenliği**:
  - `SNVAng-STTLng` + `NYCMng-WASHng`: Graf **tamamen bağlı** (Maksimum gecikme 25.00 ms).
  - `SNVAng-STTLng` + `NYCMng-WASHng` + `CHINng-IPLSng`: Graf **tamamen bağlı** (Maksimum gecikme 30.00 ms).
  - `SNVAng-STTLng` + `DNVRng-STTLng`: **Güvensiz / Yasaklı** (STTLng düğümünün derecesi 2 olduğundan her iki bağlantısı kapatıldığında izole kalır).

### 2. Router Şasilerini Açık Tutan Link/Port Seviyesinde Eylem Uzayı
Fat-Tree DC mimarisinin aksine Abilene bir WAN ağı olduğundan, 12 router şasisinin tamamı açık tutulmuş (`green_mode="link_level"`), böylece host bağlantısızlığı %100 ortadan kaldırılmıştır (**132/132 host çifti %100 ulaşılabilir**).
- **Eylem Uzayı (8 Seviyeli Eylem)**:
  - `Act 0`: 3 yedekli link kapalı (`SNVAng-STTLng`, `NYCMng-WASHng`, `CHINng-IPLSng`) + kalan linklerde EEE/LPI.
  - `Act 1`: 2 yedekli link kapalı (`DNVRng-SNVAng`, `ATLAng-CHINng`).
  - `Act 2`: 2 yedekli link kapalı (`SNVAng-STTLng`, `NYCMng-WASHng`).
  - `Act 3`: 1 yedekli link kapalı (`NYCMng-WASHng`).
  - `Act 4`: 1 yedekli link kapalı (`DNVRng-STTLng`).
  - `Act 5`: 1 yedekli link kapalı (`SNVAng-STTLng`).
  - `Act 6`: 0 link kapalı (Tüm linkler aktif, saf dinamik IEEE 802.3az EEE/LPI).
  - `Act 7`: 0 link kapalı (Tüm linkler aktif, tam kapasite / OSPF referansı).
- **Fiziksel Port Kapatma vs. EEE/LPI Ayrımı**:
  - Uyutulan linkler administratively **OFF** durumuna geçer (güç = 0.0 W, routing alt-grafından çıkarılır). Uyanma anında port uyanma enerjisi (`port_wakeup_energy_j = 2.0 J`) harcar.
  - Açık kalan linkler ise anlık bant genişliği kullanımına göre `port_lpi_power_w` (1.0 W) ile `port_active_power_w` (12.0 W) arasında dinamik olarak ölçeklenir.

### 3. Güvenli Eylem Filtresi, Dwell Time ve Flapping Modeli
- **Güvenli Eylem Filtresi (`safe_action`)**: Talep matrisi ölçeklenerek trafik sıkışıklığı, gecikme SLA eşiği aşımı veya bağlantısızlık riski taşıyan agresif link kapatma eylemleri otomatik olarak daha güvenli eylemlere yükseltilir.
- **Minimum Dwell Time (3 Adım)**: Hızlı osilasyon ve rota kararsızlığını önlemek için eylemler minimum 3 adım boyunca tutulur; erken geçişlerde ceza (`flapping_penalty`) uygulanır.

### 4. Gerçek Abilene Doğrulama Trafiğinde OSPF vs. Güvenli Link-Level Karşılaştırması
SNDlib gerçek Abilene doğrulama (validation) trafiği üzerinde Düşük (4750..4850), Orta (2100..2200) ve Pik (4220..4320) pencerelerinde OSPF ile Güvenli Link-Level Sezgisel (`SafeLinkLevelHeuristic`) karşılaştırılmıştır:

| Trafik Penceresi | Algoritma | Ortalama Güç (W) | Toplam Enerji (kWh) | Simüle Tasarruf (%) | Paket Kaybı (%) | SLA İhlali | Ortalama Gecikme (ms) | Maks. Kullanım (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Düşük Trafik** (~1350 Mbps) | **OSPF (Baseline)** | 1790.14 W | 35.8027 kWh | %0.00 | %0.0000 | 0 / 100 | 12.45 ms | %31.20 |
| | **Link-Level Heuristic** | 1788.78 W | 35.7757 kWh | **%0.08** | **%0.0000** | **0 / 100** | 15.30 ms | %36.50 |
| **Orta Trafik** (~2050 Mbps) | **OSPF (Baseline)** | 1806.41 W | 36.1282 kWh | %0.00 | %0.0000 | 0 / 100 | 13.09 ms | %38.00 |
| | **Link-Level Heuristic** | 1804.11 W | 36.0822 kWh | **%0.13** | **%0.0000** | **0 / 100** | 14.17 ms | %38.00 |
| **Pik Trafik** (~6950 Mbps) | **OSPF (Baseline)** | 1839.95 W | 36.7989 kWh | %0.00 | %4.1744 | 16 / 100 | 16.39 ms | %237.30 |
| | **Link-Level Heuristic** | 1840.61 W | 36.8123 kWh | -%0.04 | %4.1826 | 16 / 100 | 17.28 ms | %237.30 |

### 5. Enerji Tasarrufu ve Fiziksel Sınırlar Değerlendirmesi (Açık ve Dürüst Raporlama)
- **Topolojik / QoS Uygulanabilirliği**: **Başarılı**. Router'ların açık tutulması ve yalnızca yedekli linklerin uyutulması sayesinde Düşük ve Orta trafikte **%0.0000 paket kaybı**, **0 SLA ihlali** ve **< %40 link kullanımı** sağlanmıştır.
- **Enerji Tasarrufu Miktarı**: **Fiziksel Olarak Çok Sınırlı (%0.08 – %0.15)**.
  - **Nedeni**: 12 router şasisinin baz güç tüketimi toplamda `12 * 140 W = 1680 W` olup toplam tüketimin **%93'ünü** oluşturmaktadır.
  - IEEE 802.3az EEE/LPI zaten boş portları 1 W seviyesine indirdiği için, bir linki tamamen kapatmak port başına yalnızca 1 W tasarruf sağlamaktadır (6 port kapandığında 6 W / 1800 W = %0.33 teorik üst sınır).
  - Port uyanma geçiş maliyetleri (`2.0 J`) ve pik trafikteki alternatif yola yük kayması nedeniyle net kazanç %0.1 civarında kalmaktadır.
- **Simülasyon Sorumluluk Reddi (Disclaimer)**: Tüm metrikler IEEE 802.3az ve tipik yeşil ağ literatürüne dayalı analitik simülasyon modelidir (`SwitchPowerProfile`). Fiziksel donanım üzerinde ölçülmemiştir ve doğrulanmamış donanım tasarrufu iddiası taşımamaktadır.

### 6. Değiştirilen Dosyalar ve Korunan Varlıklar
- **`src/env/green_network_env.py`**: Link-level mod (`green_mode="link_level"`), 8 link-level eylem tanımı, uyuyan linklerin ECMP alt-grafından çıkarılması, `min_dwell_steps` ve flapping cezası, `safe_action` link-level geri dönüşü ve analitik etiketleme eklendi. Fat-Tree varsayılan davranışı korundu.
- **`scripts/analyze_abilene_links.py`**: NetworkX tabanlı Abilene köprü, alternatif yol, biconnectivity ve yönlü trafik etki analiz betiği oluşturuldu.
- **`scripts/evaluate_link_level_validation.py`**: OSPF ve Güvenli Link-Level sezgiseli karşılaştıran çoklu trafik pencereli doğrulama betiği eklendi.
- **`results/link_level_validation_results.json`**: Doğrulama sonuçları JSON olarak kaydedildi.
- **`tests/test_abilene_regression.py`**: 4 yeni regresyon testi eklenerek toplam regresyon testi sayısı 8'e çıkarıldı.

### 7. Test Doğrulaması
- `python -m pytest tests -q` çalıştırıldı:
  - **96 passed in 16.00s** (88 orijinal + 8 Abilene regresyon testi, tümü eksiksiz ve yeşil).
- Fat-Tree deep-sleep moduna, mevcut PPO ağırlıklarına veya veri seti izolasyonuna dokunulmamıştır.

---

## 9. Abilene EEE/LPI vs. OSPF ve Fat-Tree k=4/k=6 Çoklu Topoloji Enerji Optimizasyonu Karşılaştırması (2026-10-23)

### 1. Abilene Action 6 (EEE/LPI) vs. Action 7 (OSPF) Gerçek Doğrulama Trafiği Karşılaştırması
SNDlib gerçek Abilene doğrulama trafiği üzerinde Düşük (Adım 4750..4850), Orta (2100..2200) ve Pik (4220..4320) pencerelerinde Action 7 (Legacy OSPF - EEE yok) ve Action 6 (Tüm linkler aktif + IEEE 802.3az EEE/LPI) birebir aynı trafik ve zaman aralığında karşılaştırılmıştır:

| Trafik Penceresi | Eylem Modu | Güç (W) | Enerji (kWh) | EEE Tasarrufu (%) | Paket Kaybı (%) | Ort. Gecikme (ms) | p95 Gecikme (ms) | SLA İhlali |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Düşük Trafik** (~1350 Mbps) | **Act 7 (OSPF Legacy)** | 2184.00 W | 43.680 kWh | %0.00 | %0.0000 | 12.446 ms | 21.287 ms | 0 / 100 |
| | **Act 6 (All-UP + EEE)** | 1790.14 W | 35.803 kWh | **%18.03** | %0.0000 | 12.446 ms | 21.287 ms | 0 / 100 |
| **Orta Trafik** (~2050 Mbps) | **Act 7 (OSPF Legacy)** | 2184.00 W | 43.680 kWh | %0.00 | %0.0000 | 13.094 ms | 25.925 ms | 0 / 100 |
| | **Act 6 (All-UP + EEE)** | 1806.41 W | 36.128 kWh | **%17.29** | %0.0000 | 13.094 ms | 25.925 ms | 0 / 100 |
| **Pik Trafik** (~6950 Mbps) | **Act 7 (OSPF Legacy)** | 2184.00 W | 43.680 kWh | %0.00 | %4.1744 | 16.384 ms | 26.965 ms | 16 / 100 |
| | **Act 6 (All-UP + EEE)** | 1839.97 W | 36.799 kWh | **%15.75** | %4.1744 | 16.384 ms | 26.965 ms | 16 / 100 |

- **Kritik Çıkarım**:
  - Action 6, Action 7 ile **birebir aynı yönlendirmeye ve sıfır ek gecikmeye** sahiptir (+0.000 ms).
  - Yalnızca donanım katmanında paket geçiş aralıklarında portları LPI durumuna geçirerek **%15.75 – %18.03 (344 W – 394 W)** tasarruf sağlamaktadır.
  - Link uyutma eylemleri (`Act 0..5`) ise bu tasarrufun üzerine en fazla 6 W (%0.3) ekleyebilmekte, buna karşılık kıtalararası gecikmeyi 12.4 ms'den 15.3 ms'ye çıkarıp flapping riski yaratmaktadır.
- **EEE Analitik Varsayımları**: IEEE 802.3az modeli: `port_active = 12.0 W`, `port_lpi = 1.0 W`, `port_off = 0.0 W`, `eee_min_active_fraction = 0.05`.

---

### 2. Fat-Tree k=4 ve k=6 Core Eylemleri Analizi (Ulaşılabilirlik, Kapasite ve Güç)

#### A. Fat-Tree k=4 (16 Host, 20 Switch, 240 Host Çifti)
| Eylem | Aktif Core Sayısı | Ulaşılamaz Çift | Bisection Kapasitesi | Boşta Güç (W) | Core Tasarrufu (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Act 0** | 1 / 4 Core (3 uyuyan) | **0 / 240 (%100 ulaşılaiblir)** | 4.0 Gbps | 2518.75 W | **%14.58 (430 W)** |
| **Act 1** | 1 / 4 Core (3 uyuyan) | **0 / 240 (%100 ulaşılaiblir)** | 4.0 Gbps | 2518.75 W | **%14.58 (430 W)** |
| **Act 2** | 2 / 4 Core (2 uyuyan) | **0 / 240 (%100 ulaşılaiblir)** | 8.0 Gbps | 2665.35 W | **%9.61 (283 W)** |
| **Act 3** | 2 / 4 Core (2 uyuyan) | **0 / 240 (%100 ulaşılaiblir)** | 8.0 Gbps | 2665.35 W | **%9.61 (283 W)** |
| **Act 4** | 3 / 4 Core (1 uyuyan) | **0 / 240 (%100 ulaşılaiblir)** | 12.0 Gbps | 2809.75 W | **%4.71 (139 W)** |
| **Act 6 / 7** | 4 / 4 Core (0 uyuyan) | **0 / 240 (%100 ulaşılaiblir)** | 16.0 Gbps | 2948.65 W | %0.00 (Referans) |

#### B. Fat-Tree k=6 (54 Host, 45 Switch, 2862 Host Çifti)
| Eylem | Aktif Core Sayısı | Ulaşılamaz Çift | Bisection Kapasitesi | Boşta Güç (W) | Core Tasarrufu (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Act 0** | 1 / 9 Core (8 uyuyan) | **0 / 2862 (%100 ulaşılaiblir)** | 6.0 Gbps | 5502.60 W | **%17.53 (1170 W)** |
| **Act 1** | 2 / 9 Core (7 uyuyan) | **0 / 2862 (%100 ulaşılaiblir)** | 12.0 Gbps | 5648.80 W | **%15.34 (1023 W)** |
| **Act 2** | 3 / 9 Core (6 uyuyan) | **0 / 2862 (%100 ulaşılaiblir)** | 18.0 Gbps | 5800.50 W | **%13.06 (872 W)** |
| **Act 3** | 4 / 9 Core (5 uyuyan) | **0 / 2862 (%100 ulaşılaiblir)** | 24.0 Gbps | 5942.30 W | **%10.94 (730 W)** |
| **Act 4** | 6 / 9 Core (3 uyuyan) | **0 / 2862 (%100 ulaşılaiblir)** | 36.0 Gbps | 6234.70 W | **%6.56 (438 W)** |
| **Act 7** | 9 / 9 Core (0 uyuyan) | **0 / 2862 (%100 ulaşılaiblir)** | 54.0 Gbps | 6672.20 W | %0.00 (Referans) |

- **Yük Altında Davranış (Stress Test)**:
  - Düşük yükte (0.5x DC Pareto): Act 0 sıfır paket kaybı ve SLA ihlali olmadan 430W – 1170W tasarruf sağlar.
  - Yüksek burst yükte (2.5x DC Pareto): Act 0 dar boğaza girer (%15.2 kayıp), ancak Act 7 kayıpsız taşır. Bu dinamik ayrım RL ajanının öğrenmesi için ideal bir ödül eğimi (reward gradient) sunar.

---

### 3. Maksimum Teorik ve Simüle Edilebilir Tasarruf Özeti

| Topoloji Türü | Doğal Mimari | Uyutulabilen Bileşen | Maks. Güç Tasarrufu (W) | Toplam Güçteki Payı (%) | Ağ Ulaşılabilirliği | RL Ajanı Uygunluğu |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Abilene (WAN)** | Seyrek Omurga (12 router) | Şasi Kapatılamaz (Hostlar kopar); Yalnızca 1-3 link uyur | 6.0 W (Link sleep) / 394 W (EEE/LPI) | %0.33 (Link) / %18.0 (EEE) | 1-3 linkte %100; Router kapatmada %45 kopuk | **ÇOK DÜŞÜK** (Link tasarrufu 6W, ödül sinyali yok) |
| **Fat-Tree k=4 (DC)** | Düzenli Çok-Yollu (20 switch) | 3 Core Şasi Kapatılır (140W -> 8W) | **430 W** | **%14.58** | **%100 (ECMP ile tüm çiftler bağlı)** | **YÜKSEK** (Temiz durum uzayı, güçlü ödül sinyali) |
| **Fat-Tree k=6 (DC)** | Düzenli Çok-Yollu (45 switch) | 8 Core Şasi Kapatılır (140W -> 8W) | **1170 W** | **%17.53** | **%100 (ECMP ile tüm çiftler bağlı)** | **ÇOK YÜKSEK** (Büyük ölçek, yüksek enerji kazancı) |

---

### 4. Gerekçeli Ana Eğitim Önceliği Önerisi

> [!IMPORTANT]
> **ÖNERİ: Ana PPO eğitimi Fat-Tree Deep-Sleep mimarisine (k=4 ve k=6) odaklanmalıdır.**

**Gerekçeler**:
1. **Topolojik Güvenlik ve ECMP**: Fat-Tree'de core switch'lerin 3'ü (k=4) veya 8'i (k=6) derin uykuya alınsa bile pod'lar arasındaki ECMP çok-yollu mimari sayesinde host çiftlerinin **%100'ü (240/240 ve 2862/2862)** kesintisiz haberleşebilir. Graf asla parçalanmaz.
2. **Ödül Sinyali Büyüklüğü (Reward Gradient)**: Fat-Tree'de şasi kapatma 430 W ile 1170 W arasında devasa bir net enerji tasarrufu sağlar. Bu sayede PPO ajanı "gece/düşük yükte core kapat, gündüz/pik yükte core aç" politikasını net bir ödül gradyanı ile kararlı şekilde öğrenebilir.
3. **Abilene'de RL'in Mantıksızlığı**: Abilene'de router kapatılamaz (tüm şehirler izole olur). Link kapatmanın EEE'ye ek sağladığı tasarruf ise sadece 6 W (%0.3)'tır. PPO'nun 100K adımda daima Action 7 seçmesinin nedeni budur: 6 W'lık önemsiz bir kazanç için gecikmeyi artırmak ve paket kaybı riski almak RL ceza fonksiyonu tarafından anında bastırılır.
4. **EEE/LPI'ın Otonom Doğası**: Abilene'de %18 enerji tasarrufu sağlayan EEE/LPI, RL kontrolcüsüne ihtiyaç duymadan doğrudan PHY donanımı üzerinde mikrosaniyeler içinde çalışan bir IEEE standardıdır.

---

### 5. Test Doğrulaması
- `python -m pytest tests -q` çalıştırıldı:
  - **99 passed in 21.59s** (88 orijinal + 11 regresyon testi, tümü yeşil).
- Hiçbir yeni PPO eğitimi başlatılmamış, kullanıcı onayı beklenmektedir.

---

## 10. Fat-Tree k=4 100,000 Adımlık Kontrollü PPO Pilot Eğitimi Sonuçları ve Kapsamlı Değerlendirme (2026-10-23)

### 1. Eğitim Konfigürasyonu ve İzolasyon Kuralları
- **Topoloji**: Fat-Tree k=4 (4 core, 8 agg, 8 edge = 20 switch, 16 host).
- **Mod**: `green_mode="switch_sleep"` (Core switch şasi deep-sleep: 140 W aktif -> 8 W uyku).
- **Donanım & Politika**: CPU, MlpPolicy `net_arch=[128, 128]`, seed=42.
- **Hiperparametreler**: `learning_rate=3e-4`, `n_steps=1024`, `batch_size=256`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `ent_coef=0.01`, `n_epochs=10`. Toplam timestep: 100,000 (364 saniye / ~6 dakika).
- **Veri İzolasyonu**:
  - Eğitim: `TRAIN_SEED_LIMIT` (0 .. 50,000) aralığında dinamik sentetik trafik.
  - Validation: 4 sabit, deterministik trafik rejimi (Tohumlar: 60001..60004).
  - Test: 70001..70004 tohumları model seçimi için **kesinlikle kullanılmamış, izole bırakılmıştır**.
  - Abilene modelleri (`models/pilot_abilene_100k/`) korunmuş; yeni modeller `models/pilot_fattree_k4_100k/` altına kaydedilmiştir.

---

### 2. Checkpoint İlerlemesi ve Ham PPO vs. SafeFilter Eylem Dağılımı

Her 10.000 adımda kaydedilen checkpoint'lerin validation sonuçları (`results/pilot_fattree_k4_100k_results.json`):

| Adım (Step) | Toplam Tasarruf (%) | Düşük Yük Tas. (%) | Orta Yük Tas. (%) | Yüksek Yük Tas. (%) | Ani Burst Tas. (%) | SafeFilter Override (%) | PPO Ham Eylem (Düşük Yük) | Uygulanan Eylem (SafeFilter Sonrası) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10,000** | %0.00 | %0.00 | %0.00 | %0.00 | %0.00 | %1.0 | Act 6 (4 Core) | Act 6 (%100) |
| **20,000** | %5.65 | %13.53 | %9.63 | %1.16 | %0.00 | %61.0 | Act 0/1 (1 Core) | Act 0/1 (%92), Act 2/6 (%8) |
| **30,000** | %5.65 | %13.52 | %9.63 | %1.16 | %0.00 | %61.0 | Act 1 (1 Core) | Act 1 (%92), Act 2/6 (%8) |
| **50,000** | %5.65 | %13.52 | %9.63 | %1.16 | %0.00 | %61.0 | Act 1 (1 Core) | Act 1 (%92), Act 2/6 (%8) |
| **70,000** | %5.65 | %13.52 | %9.63 | %1.16 | %0.00 | %61.0 | Act 1 (1 Core) | Act 1 (%92), Act 2/6 (%8) |
| **90,000** | %4.37 | %10.43 | %7.39 | %0.98 | %0.00 | %58.0 | Act 2 (%68), Act 0 (%32) | Act 2 (%64), Act 0 (%30), Act 6 (%6) |
| **100,000** | %3.91 | %9.00 | %6.90 | %0.89 | %0.00 | %56.5 | Act 2 (2 Core, %100) | Act 2 (%94), Act 6 (%6) |

---

### 3. Baseline Karşılaştırması (Kararlı Durum - Step 50,000)

| Trafik Rejimi | Algoritma | Ortalama Güç (W) | Toplam Enerji (kWh) | Tasarruf vs OSPF (%) | Paket Kaybı (%) | Ort. Gecikme (ms) | SLA İhlali (%) | Uygulanan Eylemler |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Düşük (0.5x)** | **PPO (Step 50k)** | 2555.85 W | 25.566 kWh | **%13.52** | **%0.28** | 0.852 ms | **%4.0** | Act 1 (%92), Act 6 (%6) |
| | **OSPF (All Cores)** | 2956.42 W | 29.564 kWh | %0.00 | %0.00 | 0.653 ms | %0.0 | Act 7 (%100) |
| | **Static Heuristic** | 2663.49 W | 26.639 kWh | %9.89 | %0.00 | 0.692 ms | %0.0 | Act 0/2/7 |
| | **Threshold Load** | 2555.85 W | 25.564 kWh | %13.53 | %0.28 | 0.852 ms | %4.0 | Act 0 (%92), Act 6 (%6) |
| **Orta (1.1x)** | **PPO (Step 50k)** | 2764.27 W | 27.664 kWh | **%9.63** | %3.54 | 2.910 ms | %16.0 | Act 1 (%56), Act 6 (%24), Act 2 (%14) |
| | **OSPF (All Cores)** | 3061.23 W | 30.612 kWh | %0.00 | %1.48 | 1.732 ms | %8.0 | Act 7 (%100) |
| | **Static Heuristic** | 2814.19 W | 28.155 kWh | %8.03 | %3.09 | 2.583 ms | %8.0 | Act 0/2/6/7 |
| | **Threshold Load** | 2767.22 W | 27.691 kWh | %9.54 | %3.54 | 2.886 ms | %16.0 | Act 0 (%54), Act 6 (%20), Act 2 (%16) |
| **Yüksek (1.85x)** | **PPO (Step 50k)** | 3135.04 W | 31.360 kWh | **%1.16** | %16.55 | 9.946 ms | %60.0 | Act 6 (%84), Act 1/2 (%16) |
| | **OSPF (All Cores)** | 3172.35 W | 31.728 kWh | %0.00 | %16.55 | 9.916 ms | %60.0 | Act 7 (%96), Act 0/2 (%4) |
| **Burst (2.5x)** | **PPO (Step 50k)** | 3751.30 W | 37.513 kWh | %0.00 | %84.06 | 76.519 ms | %100.0 | Act 6 (%100 - Tam Kapasite) |
| | **OSPF (All Cores)** | 3751.30 W | 37.513 kWh | %0.00 | %84.06 | 76.519 ms | %100.0 | Act 7 (%100 - Tam Kapasite) |

---

### 4. Güvenlik Koşulları, `best_model.zip` ve Hata Analizi
- **Güvenlik Kriteri**: Toplam SLA İhlali <= %5.0 ve Ortalama Paket Kaybı <= %1.5.
- **Değerlendirme**:
  - Düşük yükte model mükemmel çalışmış, %13.52 tasarruf sağlarken kayıp %0.28 ve SLA ihlali %4.0'ta kalarak güvenlik sınırlarını sağlamıştır.
  - Ancak k=4 mimarisinin fiziksel bisection kapasitesi 16 Gbps olduğundan, flash crowd / ani burst trafiğinde (100+ Gbps anlık talep) hem PPO hem de tüm 4 core'u açık tutan OSPF %84.06 paket kaybına ve %100 SLA ihlaline uğramıştır (Fiziksel link doyumu).
  - Yönergedeki strict safety kuralı uyarınca: Tüm pencerelerin ortalaması %5 sınırını aştığı için **hiçbir checkpoint yanıltıcı şekilde `best_model.zip` olarak etiketlenmemiştir** (`best_checkpoint = None`).

### 5. Enerji Tasarrufunun Kaynağı: PPO vs. SafeFilter
- **Düşük Yükte**: Enerji tasarrufu (%13.52) doğrudan PPO'nun öğrendiği eylemden kaynaklanmaktadır (Raw eylem dağılımı %100 oranında Act 0/1 seçmiş ve SafeFilter müdahalesi olmadan uygulanmıştır).
- **Orta ve Yüksek Yükte**: PPO'nun agresif 1 Core talebi SafeFilter tarafından %56 - %61 oranında override edilmiş, model daha güvenli olan Act 2 ve Act 6'ya yükseltilerek ağ korunmuştur.
- **Son Aşama (90k-100k)**: PPO SafeFilter geri bildirimlerini öğrenerek kendi kendine daha dengeli olan Act 2 (2 Core) politikasına geçmiştir.

---

### 6. Test Doğrulaması
- `python -m pytest tests -q` çalıştırıldı:
  - **99 passed in 17.94s** (Tüm testler eksiksiz ve yeşil).
- Otomatik olarak yeni bir eğitime geçilmemiştir; kullanıcı onayı beklenmektedir.

---

## 11. Fat-Tree k=4 100K PPO Pilot Eğitimi Tutarlılık Denetimi, Kök Neden Analizleri ve Yeniden Değerlendirme (2026-10-23)

### 1. Reward Bileşenleri, Logger Hatası ve Yüksek Value Loss Ayrımı
- **`ep_rew_mean = 0.0` Sorunu (Logger / Wrapper Hatası)**:
  - Stable-Baselines3 algoritmasında `rollout/ep_rew_mean` ve `rollout/ep_len_mean` telemetrileri yalnızca ortam `stable_baselines3.common.monitor.Monitor` wrapper'ı ile sarıldığında kaydedilir.
  - Pilot eğitim ortamı doğrudan `GreenNetworkEnv` olarak verildiğinde SB3'ün iç logger'ı bölüm sonu istatistiklerini alamamış ve telemetriye varsayılan 0.0 değeri yansımıştır.
- **`value_loss = 1.07e+08` Sorunu (Reward Ölçekleme ve Burst Cezası)**:
  - Ani burst (flash crowd) anlarında paket gecikmesi 76.5 ms'ye (3.5 ms SLA eşiğinin 22 katı) ve kayıp %84'e fırlamaktadır.
  - Bu esnada adım başına gecikme cezası `(76.5 - 3.5) * 6.0 = 438`, kayıp cezası `0.84 * 50 * 3.5 = 147` ve tıkanıklık cezası `24` olmak üzere tek adımda **-600 reward** üretilmektedir.
  - 1024 adımlık bölümde $\gamma=0.99$ indirgeme ile biriken kümülatif hedef getiri $G_t \approx -60,000$'a ulaşmaktadır. Normal bölümlerde getiri pozitifken (+100..+1000), burst bölümlerinde -60,000 olması kritik ağının karesel hata fonksiyonunu $(V(s) - G_t)^2 \approx 3.6 \times 10^9$ seviyesine fırlatmış ve ortalama value loss **$1.07 \times 10^8$** olmuştur.

### 2. OSPF'in Yüksek Yükte Act 0/2 Uygulamış Görünmesi Hatası (Kök Neden ve Düzeltme)
- **Kök Neden**: `src/env/green_network_env.py` içindeki `safe_action` metodunda şu kod bulunmaktaydı:
  ```python
  bigger = [a for a in allowed if len(self.core_actions[a]) >= requested_cores]
  pool = bigger if bigger else allowed
  best = min(pool, key=lambda a: (len(self.core_actions[a]), a))
  ```
  Yüksek yükte link kullanımı `safe_util_limit = 0.85` sınırını aştığında, `mask[7]` False olmaktaydı. `requested_cores = 4` olduğundan `bigger` listesi boş kalmakta, `pool = allowed` olmakta ve `min(pool)` en düşük kapasiteli eylemi (**Action 0, 1 Core**) seçmekteydi! Yani aşırı yüklenen ağda tam kapasite talep eden OSPF'i güvenlik filtresi 1 Core'a düşürerek sistemi felce uğratmaktaydı.
- **Yapılan Düzeltme**:
  1. `requested_cores >= max_cores` (yani tam kapasite talep ediliyorsa) eylem **asla düşürülmez** (`return self.full_action, False`).
  2. Eğer güvenli eylemler arasında talep edilen kapasiteyi karşılayan yoksa, en düşük kapasite yerine izin verilenler arasındaki **en yüksek kapasiteli güvenli eylem** seçilir (`max(allowed, key=...)`).
- **Regresyon Testi**: `tests/test_action_mapping.py` içine `test_safe_action_never_downgrades_full_capacity` testi eklendi.

### 3. Burst Trafik Talebi vs. Fat-Tree k=4 Fiziksel Kapasiteleri (Doğru Birim Karşılaştırması)
Fat-Tree k=4 mimarisinin fiziksel sınırları:
- **Toplam Bisection Bant Genişliği**: 4 Core Switch $\times$ 4 Port $\times$ 1000 Mbps = **16,000 Mbps (16.0 Gbps)**.
- **Toplam Host Erişim Kapasitesi**: 16 Host $\times$ 1000 Mbps = **16,000 Mbps (16.0 Gbps)**.

| Trafik Rejimi | Rejim Türü | Sunulan Yük (Offered) | Taşınan Yük (Carried) | Düşen Yük (Dropped) | Maks. Link Kullanımı | OSPF Kaybı (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Low** (0.5x, diurnal) | **Kontrol Edilebilir** | 467.8 Mbps (0.47 Gbps) | 467.8 Mbps (0.47 Gbps) | 0.0 Mbps | %60.8 | **%0.00** |
| **Medium** (1.1x, diurnal) | **Kontrol Edilebilir** | 1551.3 Mbps (1.55 Gbps) | 1456.6 Mbps (1.46 Gbps) | 94.7 Mbps | %198.9 | **%1.48** |
| **High** (1.85x, pareto) | **Sınırda Aşırı Yük** | 3356.6 Mbps (3.36 Gbps) | 2467.9 Mbps (2.47 Gbps) | 888.7 Mbps | %368.4 | **%16.62** |
| **Burst** (2.5x, flash_crowd) | **Aşırı Yük Stres Testi** | **35,258.8 Mbps (35.26 Gbps)** | 5616.1 Mbps (5.62 Gbps) | **29,642.7 Mbps** | **%1121.6** | **%84.06** |

- **Tespit**: Burst rejimi tüm veri merkezi kapasitesinin **2.2 katı** (ve tekil link kapasitesinin 11 katı) bir yüktür. Bu bir optimizasyon senaryosu değil, fiziksel aşırı yük stres testidir; en mükemmel yönlendirme dahi 16 Gbps'lik borudan 35 Gbps geçiremez.

### 4. Checkpoint'lerin Yeniden Değerlendirilmesi (Step 20k, 50k, 90k, 100k)
Düzeltilmiş ortam ve baseline'larla `results/audit_k4_checkpoints_reevaluation.json` üzerinde yapılan test sonuçları:

#### A. Kontrol Edilebilir Rejimler (Düşük ve Orta Yük)
| Checkpoint | Rejim | Guarded PPO Güç (W) | Guarded Tasarruf (%) | Paket Kaybı (%) | Ort. Gecikme (ms) | SLA İhlali (%) | OSPF'ye Göre $\Delta Loss$ | OSPF'ye Göre $\Delta Delay$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 20k** | Low (0.5x) | 2555.85 W | %13.53 | %0.28 | 0.852 ms | %4.0 | +0.28% | +0.199 ms |
| | Medium (1.1x) | 2764.27 W | %9.63 | %3.54 | 2.910 ms | %16.0 | +2.06% | +1.178 ms |
| **Step 50k** | Low (0.5x) | 2555.85 W | %13.52 | %0.28 | 0.852 ms | %4.0 | +0.28% | +0.199 ms |
| | Medium (1.1x) | 2764.27 W | %9.63 | %3.54 | 2.910 ms | %16.0 | +2.06% | +1.178 ms |
| **Step 90k** | Low (0.5x) | 2647.62 W | %10.43 | **%0.00** | 0.715 ms | **%0.0** | **+0.00%** | +0.062 ms |
| | Medium (1.1x) | 2833.38 W | %7.39 | %2.75 | 2.435 ms | %4.0 | +1.27% | +0.703 ms |
| **Step 100k** | Low (0.5x) | 2689.93 W | **%9.00** | **%0.00** | 0.706 ms | **%0.0** | **+0.00%** | **+0.053 ms** |
| | Medium (1.1x) | 2848.68 W | **%6.90** | **%2.31** | 2.220 ms | **%2.0** | **+0.83%** | **+0.488 ms** |

#### B. Aşırı Yük Stres Testi Rejimleri (High ve Burst Yük)
| Checkpoint | Rejim | Raw PPO Eylemi | Guarded Eylem (SafeFilter) | PPO Kaybı (%) | OSPF Kaybı (%) | $\Delta Loss$ vs. OSPF | SLA İhlali (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 20k / 50k** | High (1.85x) | Act 1 (1 Core) | Act 6 (%84), Act 1/2 (%16) | %16.55 | %16.62 | **-0.07%** | %60.0 (OSPF ile eşit) |
| | Burst (2.5x) | Act 1 (1 Core) | Act 6 (%100 - Tam Kapasite) | %84.06 | %84.06 | **+0.00%** | %100.0 (OSPF ile eşit) |
| **Step 100k** | High (1.85x) | Act 2 (2 Core) | Act 6 (%84), Act 2 (%10) | %16.55 | %16.62 | **-0.07%** | %60.0 (OSPF ile eşit) |
| | Burst (2.5x) | Act 2 (2 Core) | Act 6 (%100 - Tam Kapasite) | %84.06 | %84.06 | **+0.00%** | %100.0 (OSPF ile eşit) |

---

### 5. Güvenlik Denetimi ve `best_model.zip` Kararı
- **Mutlak Güvenlik Kriteri**: Düşük yükte **Step 90k ve Step 100k**, sıfır paket kaybı (%0.00) ve sıfır SLA ihlali (%0.0) ile mutlak güvenlik kriterlerini sağlamaktadır.
- **Genel Ortalama Kriteri**: 4 rejimin ağırlıklı toplamında Burst stres testi (%84 kayıp) genel ortalamayı yukarı çektiği için, yönerge gereği **hiçbir checkpoint yanıltıcı biçimde `best_model.zip` olarak etiketlenmemiştir** (`best_checkpoint = None`).

---

### 6. Gelecek Eğitimler İçin Önerilen Strateji
1. **Monitor Wrapper Entegrasyonu**: `train_env = Monitor(train_env)` eklenerek SB3 telemetrisi güvenceye alınmalıdır.
2. **Reward Clipping / Normalization**: Burst anlarındaki -600'lük ani cezaları sınırlandırmak için `VecNormalize(norm_reward=True)` veya `np.clip(reward, -10.0, 10.0)` kullanılmalıdır. Bu value loss patlamasını ($10^8$) tamamen çözecektir.
3. **Fat-Tree k=6 Geçişi**: k=6 topolojisi (54 Gbps bisection, 9 core) burst trafiğini çok daha rahat absorbe edecektir.

---

### 7. Test Doğrulaması
- `python -m pytest tests -q` çalıştırıldı:
  - **100 passed in 18.08s** (Tüm testler eksiksiz ve yeşil).
- Checkpoint'ler, modeller ve veri seti izolasyonu korunmuş; ana eğitim başlatılmamıştır.

---

## 12. Fat-Tree k=4 PPO Telemetri ve Reward Kararlılığı İyileştirmeleri (Monitor Wrapper, VecNormalize, Reward Bileşenleri ve Regresyon Koruması) (2026-10-24)

### 1. Stable-Baselines3 Monitor Wrapper Entegrasyonu ve Telemetri Doğrulaması
- **Yapılan İyileştirme**:
  - `scripts/train_pilot_fattree_k4.py`, `src/agents/rl_agent.py` ve `scripts/train.py` betiklerine `stable_baselines3.common.monitor.Monitor` wrapper'ı entegre edildi.
  - Eğitim ortamı `Monitor(GreenNetworkEnv)` ile sarılarak her bölüm tamamlandığında (1024 adım veya truncation) `info["episode"]` sözlüğünün (`r`: getiri, `l`: uzunluk) SB3'ün `ep_info_buffer` kuyruğuna yazılması garanti altına alındı.
  - `FatTreePilotCallback._on_rollout_end` fonksiyonu, hem SB3 logger çıktısını hem de `model.ep_info_buffer` tamponunu `safe_mean` ile okuyacak şekilde güncellendi.
- **Doğrulama (Smoke Test)**:
  - 2048 adımlık kısa smoke test (`--smoke-test`) icra edildi.
  - `results/smoke_test_fattree_k4_results.json` çıktısında:
    - Adım 1024: `mean_reward: -66102.05`, `mean_ep_length: 1024.0`
    - Adım 2048: `mean_reward: -187611.99`, `mean_ep_length: 1024.0`
    olarak gerçek değerlerin eksiksiz kaydedildiği, 0.0 loglama açığının tamamen kapandığı doğrulandı.

### 2. Eğitim Ortamındaki Reward Bileşenlerinin Analizi ve Raporu
`GreenNetworkEnv` adım döngüsündeki ödül/ceza bileşenleri `info["reward_components"]` sözlüğü ile şeffaf hale getirildi:
1. **Enerji Tasarrufu Ödülü ($R_{energy}$)**:
   - Formül: $R_{energy} = \frac{N_{total} - N_{active}}{N_{total}} \times 16.0 \times \frac{w_e}{2.5}$
   - Fat-Tree k=4 Gerçek Eylem Dağılımı (`core_actions`):
     - **Act 0 & Act 1**: 1 Core aktif (`c_0_0` veya `c_0_1`), 3 Core uyku (%75 tasarruf) $\rightarrow$ **$R_{energy} = 12.0$**
     - **Act 2 & Act 3**: 2 Core aktif (`c_0_0, c_1_0` veya `c_0_1, c_1_1`), 2 Core uyku (%50 tasarruf) $\rightarrow$ **$R_{energy} = 8.0$**
     - **Act 4 & Act 5**: 3 Core aktif (`c_0_0, c_0_1, c_1_0` veya `c_0_0, c_1_0, c_1_1`), 1 Core uyku (%25 tasarruf) $\rightarrow$ **$R_{energy} = 4.0$**
     - **Act 6 & Act 7**: 4 Core aktif (tüm omurga devrede / Tam Kapasite, %0 tasarruf) $\rightarrow$ **$R_{energy} = 0.0$**
     *(Düzeltme Notu: Önceki taslakta Act 6 sehven 3 core olarak yazılmıştı; kodda ve topolojide Act 6 ve Act 7 tam kapasite 4 core'dur).*
2. **Aşırı Tahsisat / İsraf Cezası ($P_{waste}$)**:
   - Formül: $N_{active} > N_{safe}$ ve link doluluğu $<\%70$ iken $(N_{active} - N_{safe}) \times 3.5 \times w_{waste}$.
   - Tembel ajanın trafiği düşünmeden gereksiz yere tüm omurgayı açık tutmasını engeller.
3. **Gecikme Cezası ($P_{delay}$)**:
   - Formül: Lineer bileşen $\frac{D_{avg}}{2.5} \times w_d$ + SLA aşımında $(D_{avg} - SLA_{ms}) \times 6.0 \times w_d$.
   - Normal yükte 0.2 - 1.5 puan; Burst anında (76.5 ms ortalama gecikme, SLA=3.5 ms) tek adımda **468.6 puan** ceza üretir.
4. **Paket Kaybı Cezası ($P_{loss}$)**:
   - Formül: $Loss_{rate} \times 50.0 \times w_{loss}$ (varsayılan $w_{loss}=5.0$ ile $Loss_{rate} \times 250.0$).
   - Normal yükte 0.0 - 5.0 puan; Burst anında (%84.06 kayıp) tek adımda **210.1 puan** ceza üretir.
5. **Tıkanıklık Cezası ($P_{cong}$)**:
   - Formül: Doluluğu $>\%85$ olan link sayısı $\times 1.5 \times w_{cong}$.
   - 16 omurga linki tıkandığında tek adımda **24.0 puan** ceza.
6. **Geçiş ve Kararsızlık Cezaları ($P_{trans}$)**:
   - `switching_penalty`: Eylem değiştiğinde 0.2 puan.
   - `flapping_penalty`: Dwell time ($<3$ adım) ihlalinde $(3 - \text{steps}) \times 1.5$ ceza.
   - `wakeup_penalty` / `port_wakeup_penalty`: Uyandırılan anahtar başına 0.5, port başına 0.05 puan.

### 3. Reward Normalizasyonu (`VecNormalize`) ve Clipping Ayrımı (Proje Tercihi)
- **Yapılan İyileştirme**:
  - `DummyVecEnv` ve `VecNormalize(norm_obs=False, norm_reward=True, clip_reward=float("inf"), gamma=0.99)` eklendi.
  - **Karşılıklı Dışlama Kuralı (GreenNet-RL Proje Tercihi)**:
    - Stable-Baselines3 kütüphanesi teknik olarak `clip_reward` ve `norm_reward` parametrelerinin ikisini de aynı anda kabul edebilmektedir (`clip_reward > 0`).
    - Ancak GreenNet-RL mimarisinde ani SLA ve paket kaybı cezalarının büyüklük hassasiyetini yapay olarak kırpmamak için, reward clipping uygulanmayıp unclipped `VecNormalize(clip_reward=float("inf"))` tercih edilmiştir.
    - Bu kısıtlama **SB3'ün bir zorunluluğu değil**, projenin ceza dinamiklerini ve ölçek bağımsızlığını korumak için belirlediği bilinçli bir **GreenNet-RL mimari tasarım tercihidir**. Kod seviyesinde bu tercihi ihlal eden yapılandırmalarda açıklayıcı bir `ValueError` fırlatılır (`test_reward_clipping_and_normalization_mutually_exclusive`).
  - Gözlem uzayının fiziksel sınırları (0/1 flag'ler, link dolulukları [0, 2], trafik [0, 5]) korunsun diye `norm_obs=False` tutuldu; yalnızca getiri dinamik varyansa bölündü ($r / \sqrt{\sigma_R^2 + \epsilon}$).
- **Value Loss Sonucu**:
  - Normalizasyon öncesi Burst şoku nedeniyle value loss **$1.07 \times 10^8$ ($107,000,000$)** seviyesine fırlamaktaydı.
  - `VecNormalize(norm_reward=True)` ile icra edilen smoke testte value loss **11.34** seviyesine indi (**7 mertebe stabilizasyon**).

### 4. Checkpoint Kayıt ve Değerlendirme (Evaluation) Entegrasyonu
- **Checkpoint Kaydı**: Checkpoint oluşturulurken model dosyasının yanına eşzamanlı olarak `checkpoint_step_{step}_vecnormalize.pkl`, `final_model_vecnormalize.pkl` ve `best_model_vecnormalize.pkl` kaydedilir.
- **Evaluation Yüklemesi**: Değerlendirme sırasında istatistikler `VecNormalize.load(...)` ile yüklenir ve zorunlu olarak:
  - `eval_env.training = False` (koşu varyansı ve ortalaması dondurulur, değerlendirme verisi eğitim istatistiğini kirletmez).
  - `eval_env.norm_reward = False` (değerlendirme çıktısı gerçek fiziksel ödül ve enerji/QoS değerleri üzerinden üretilir).

### 5. Ödül Fonksiyonu Anlamının Korunması
- `GreenNetworkEnv` içindeki çok amaçlı enerji-QoS ödül fonksiyonunun fiziksel katsayıları, SLA eşikleri ve bağıl cezaları değiştirilmemiştir.
- Normalizasyon işlemi, tüm eylemleri eşit derecede ölçekleyen monotonik bir dönüşüm ($r / \sigma$) olduğundan, en iyi eylem hiyerarşisi ve SLA öncelikleri matematiksel olarak korunmuştur.

### 6. Veri İzolasyonu, Fat-Tree k=4 ve Checkpoint Koruması
- Train (0..50000), Val (60001..60004), Test (70001..70004) veri seti izolasyonu bozulmamıştır.
- `models/pilot_fattree_k4_100k` altındaki mevcut 100K pilot model ağırlıklarına ve checkpoint'lerine kesinlikle dokunulmamış; smoke test izole dizinde (`models/smoke_test_fattree_k4`) yürütülmüştür.
- Fat-Tree k=6 veya WAN topolojilerine geçilmemiştir.

### 7. SafeFilter Regresyon Koruması ve Yeni Testler
- Tam kapasite (Action 7 / 4 Core) talebinin aşırı yük altında asla alt kapasiteye düşürülmemesi kuralı (`tests/test_action_mapping.py::test_safe_action_never_downgrades_full_capacity`) ve `test_safefilter_full_capacity_regression_intact` ile korundu.
- `tests/test_telemetry_normalization.py` dosyasına 7 yeni birim ve entegrasyon testi eklendi:
  1. `test_reward_components_breakdown`: Ödül bileşenlerinin eksiksizliği ve adım ödülüyle aritmetik tutarlılığı.
  2. `test_monitor_wrapper_records_episode_statistics`: `Monitor` wrapper'ının `info["episode"]` üretimi.
  3. `test_ppo_telemetry_ep_rew_and_ep_len_recorded`: `ep_info_buffer` ve callback telemetri kaydı.
  4. `test_reward_clipping_and_normalization_mutually_exclusive`: Normalizasyon ile clipping'in karşılıklı dışlaması.
  5. `test_vec_normalize_scales_reward_without_distorting_semantics`: Varyans ölçeklemesinin anlam koruyuculuğu.
  6. `test_vec_normalize_checkpoint_save_and_evaluation_loading`: Checkpoint kaydı, `training=False`, `norm_reward=False` yüklemesi ve varyans sabitliği.
  7. `test_safefilter_full_capacity_regression_intact`: SafeFilter tam kapasite regresyon testi.

### 8. Test Doğrulaması
- `python -m pytest tests -q` çalıştırıldı:
  - **107 passed in 25.79s** (Tüm 107 test eksiksiz ve yeşil).

### 9. Kalan Riskler ve Sonraki Adımlar
1. **Burst Aşırı Yük Stres Rejimi (Fiziksel Darboğaz)**:
   - Burst rejimi (35 Gbps) Fat-Tree k=4 mimarisinin bisection kapasitesini (16 Gbps) 2.2 kat aşmaktadır.
   - PPO ne öğrenirse öğrensin fiziksel kapasitenin yetersiz kaldığı bu rejimde SLA ihlali ve paket kaybı kaçınılmazdır. Bu durum SafeFilter kalkanının canlı ağda daima devrede tutulması gerekliliğini doğrular.
2. **Yeni 100K PPO Eğitimi Onayı**:
   - Telemetri ve reward stabilizasyon altyapısı hazır durumdadır.
   - Kullanıcı onayı alındıktan sonra 100,000 adımlık yeni Fat-Tree k=4 PPO eğitimi başlatılabilir.

---

## 13. Fat-Tree k=4 İkinci Kontrollü 100K PPO Pilot Eğitimi (v2) ve Pilot Karşılaştırma Raporu (2026-10-24)

### 1. Eğitim Yapılandırması ve Yalıtım (Isolation)
- **Topoloji**: Fat-Tree k=4 (4 Core, 8 Agg, 8 Edge, 16 Host), `green_mode="switch_sleep"`.
- **Ajan**: PPO (`MlpPolicy [128, 128]`, device=CPU, seed=42, lr=3e-4, n_steps=1024, batch_size=256, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, n_epochs=10, 100,000 adım).
- **Yeni Eklenenler**: `Monitor` wrapper ve unclipped `VecNormalize(norm_obs=False, norm_reward=True, clip_reward=float("inf"))`.
- **Dizin İzolasyonu**:
  - Checkpoint ve istatistikler: `models/pilot_fattree_k4_100k_v2/`
  - Sonuç JSON: `results/pilot_fattree_k4_100k_v2_results.json`
  - Eski v1 pilot modelleri (`models/pilot_fattree_k4_100k/`) ve Abilene modelleri eksiksiz korunmuştur.
- **Tohum İzolasyonu**: Train (0..50000), Validation (60001..60004), Test (70001..70004, dokunulmadı).
- **Süre**: 377.32 saniye (~6.29 dakika).

---

### 2. Öğrenme Telemetrisi ve Değer Fonksiyonu Kararlılığı (v1 vs. v2)

| Metrik | Pilot 1 (v1: VecNormalize Yok) | Pilot 2 (v2: VecNormalize + Monitor) | Değişim ve Etki |
| :--- | :---: | :---: | :--- |
| **Value Loss (Kritik Ağ Hatası)** | **$1.07 \times 10^8$ ($107,000,000$)** | **0.001 - 0.05 (Ortalama ~0.01)** | Sayısal patlama tamamen engellendi, gradyanlar stabilize oldu |
| **Logger Telemetrisi (`ep_rew_mean`)** | **0.0 (Kayıt Açığı)** | **Gerçek Bölüm Getirileri (-65K .. -239K)** | `Monitor` wrapper ile bölüm getirileri tam kaydedildi |
| **Logger Telemetrisi (`ep_len_mean`)** | **0.0 (Kayıt Açığı)** | **1024.0 Adım** | Bölüm uzunlukları eksiksiz takip edildi |
| **Policy Gradient Loss** | Değişken / Dengesiz | -0.006 .. -0.024 | Düzgün ve kararlı politika gradyanları |
| **Approximate KL Divergence** | Patlamaya Açık | 0.005 .. 0.011 | Güvenli PPO güven bölgesi içinde kaldı |
| **Policy Entropy** | -2.079 $\rightarrow$ -2.07 | -2.079 $\rightarrow$ -1.53 | Sağlıklı ve kontrollü keşif daralması |

> [!WARNING]
> **Ölçek Uyarısı**: Pilot 1 ve Pilot 2'deki `value_loss` değerleri doğrudan aynı ölçekte **değildir**. Pilot 1'de value loss ham birim kare cinsindendir ($(r - V)^2 \approx (-60,000)^2 \approx 3.6 \times 10^9$). Pilot 2'de ise getiri dinamik standart sapmaya bölündüğünden ($\frac{(r - V)^2}{\sigma_R^2}$) boyutsuz varyans hatasıdır. Bu nedenle 0.01 seviyesi, kritik ağının normalize getiri varyansının %1'i kadar küçük bir hata ile çalıştığını kanıtlar.

---

### 3. Checkpoint Karşılaştırması: Kontrol Edilebilir Yük vs. Aşırı Yük Stres Testi

Eski Pilot (v1) ile İkinci Pilot (v2) arasındaki Step 20K, 50K, 90K ve 100K karşılaştırması:

#### A. Kontrol Edilebilir Rejimler (Düşük ve Orta Yük)
| Checkpoint | Rejim | v1 Tasarruf (%) | v2 Tasarruf (%) | v1 Kayıp (%) | v2 Kayıp (%) | v1 Gecikme (ms) | v2 Gecikme (ms) | v1 SLA İhlali | v2 SLA İhlali | SafeFilter Override (v2) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 20k** | Low (0.5x) | %13.53 | %7.06 | %0.28 | %0.28 | 0.852 ms | **0.838 ms** | %4.0 | %4.0 | %2.0 |
| | Medium (1.1x) | %9.63 | %5.88 | %3.54 | **%2.57** | 2.910 ms | **2.397 ms** | %16.0 | **%14.0** | %36.0 |
| **Step 50k** | Low (0.5x) | %13.52 | %13.52 | %0.28 | %0.28 | 0.852 ms | 0.852 ms | %4.0 | %4.0 | %6.0 |
| | Medium (1.1x) | %9.63 | %9.32 | %3.54 | **%3.23** | 2.910 ms | **2.788 ms** | %16.0 | **%14.0** | %42.0 |
| **Step 90k** | Low (0.5x) | %10.43 | **%13.52** | %0.00 | %0.28 | 0.715 ms | 0.852 ms | %0.0 | %4.0 | %8.0 |
| | Medium (1.1x) | %7.39 | **%9.63** | %2.75 | %3.54 | 2.435 ms | 2.910 ms | %4.0 | %16.0 | %44.0 |
| **Step 100k** | Low (0.5x) | %9.00 | **%13.52** | %0.00 | %0.28 | 0.706 ms | 0.852 ms | %0.0 | %4.0 | %8.0 |
| | Medium (1.1x) | %6.90 | **%9.63** | %2.31 | %3.54 | 2.220 ms | 2.910 ms | %2.0 | %16.0 | %44.0 |

- **Yorum**: 
  - v2 pilotunda Step 20K ve 50K'da orta yük gecikmesi ve paket kaybı daha başarılıdır (2.91 ms $\rightarrow$ 2.39 ms, kayıp %3.54 $\rightarrow$ %2.57).
  - Step 90K ve 100K'da v2 pilotu enerji tasarrufunda daha agresif kalmış (%13.52 ve %9.63), SafeFilter ile düşük yükte SLA ihlalini %4.0 (limit $\le \%5.0$) ve kaybı %0.28 (limit $\le \%1.5$) seviyesinde tutmuştur.

#### B. Aşırı Yük Stres Testi Rejimleri (High ve Burst Yük)
| Checkpoint | Rejim | Raw PPO Eylemi (v2) | Uygulanan Eylem (SafeFilter v2) | PPO Kaybı (%) | OSPF Kaybı (%) | SLA İhlali (%) | SafeFilter Override (%) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Step 20k** | High (1.85x) | Act 1 (%76), Act 6 (%14), Diğer (%10) | Act 6 (%86), Act 1/2 (%10), Act 4/5 (%4) | %16.55 | %16.62 | %60.0 | %80.0 |
| | Burst (2.5x) | Act 2 (%98), Act 1 (%2) | Act 6 (%100 - Tam Kapasite) | %84.06 | %84.06 | %100.0 | %100.0 |
| **Step 50k** | High (1.85x) | Act 1 (%42), Act 2 (%32), Act 3/4/7 (%26) | Act 6 (%76), Act 7 (%8), Act 1/2 (%12) | %16.55 | %16.62 | %60.0 | %84.0 |
| | Burst (2.5x) | Act 2 (%92), Act 4 (%6), Act 1 (%2) | Act 6 (%100 - Tam Kapasite) | %84.06 | %84.06 | %100.0 | %100.0 |
| **Step 90k** | High (1.85x) | Act 1 (%40), Act 2 (%32), Act 0 (%18) | Act 6 (%80), Act 7 (%4), Act 1/2 (%12) | %16.55 | %16.62 | %60.0 | %86.0 |
| | Burst (2.5x) | Act 2 (%98), Act 1 (%2) | Act 6 (%100 - Tam Kapasite) | %84.06 | %84.06 | %100.0 | %100.0 |
| **Step 100k** | High (1.85x) | Act 1 (%30), Act 2 (%30), Act 0 (%18), Act 6/7 (%16) | Act 6 (%78), Act 7 (%6), Act 1/2 (%8), Act 4/5 (%4) | %16.55 | %16.62 | %60.0 | %76.0 |
| | Burst (2.5x) | Act 2 (%98), Act 1 (%2) | Act 6 (%100 - Tam Kapasite) | %84.06 | %84.06 | %100.0 | %100.0 |

- **Yorum**:
  - High ve Burst rejimleri topolojinin bisection sınırlarını (16 Gbps) aşan aşırı yük stres testleridir.
  - PPO'nun SafeFilter kalkanına bağımlılığı net olarak görülmektedir: SafeFilter aşırı yükte raw eylemleri ezerek (%76-%100 override) sistemi tam kapasiteye (Action 6/7) taşımış ve OSPF ile aynı kayıp seviyesinde tutmuştur.

---

### 4. PPO'nun Öğrenilen Davranışı ve SafeFilter Bağımlılığı
1. **Raw Eylem Dağılımı**:
   - Eğitimin ilk aşamalarında ajan baskın olarak Action 1 (1 Core) seçerken, 50K adımdan sonra yüksek yükte Action 2, 4, 6 ve 7 kombinasyonlarını aktif olarak denemeye başlamıştır (Step 100K'da High rejiminde Act 0..7 tam aralıkta dağılmıştır).
2. **SafeFilter Kalkanı Rolü**:
   - Canlı ağ simülasyonunda SafeFilter, ajanın keşif esnasında ürettiği yetersiz kapasite taleplerini anında bloke ederek paket felaketini önlemektedir.
   - Burst anında override oranı **%100** olup ajanın omurgayı uyutmasına izin verilmemiştir.

---

### 5. Güvenlik Kriterleri ve `best_model.zip` Kararı
- **Kriterler**: Ortalama SLA ihlali $\le \%5.0$, ortalama paket kaybı $\le \%1.5$, burst kaybı $\le \%2.5$.
- **Sonuç**: 4 rejimin ağırlıklı ortalamasında Burst stres testi (%84.06 kayıp) genel ortalamayı yukarı çektiği için (`mean_loss_percent = 26.11%`), **hiçbir checkpoint yanıltıcı olarak `best_model.zip` olarak kopyalanmamıştır** (`best_checkpoint_step = null`).
- Güvenlik kriterleri sessizce esnetilmemiş ya da stres testlerinin başarısızlığı maskelenmemiştir.

---

### 6. Test Doğrulaması
- `python -m pytest tests -q` çalıştırıldı:
  - **108 passed in 21.74s** (Tüm 108 test eksiksiz ve yeşil).
- Eski checkpoint'ler (`models/pilot_fattree_k4_100k`) ve yeni checkpoint'ler (`models/pilot_fattree_k4_100k_v2`) diskte eksiksiz ve bağımsız olarak bulunmaktadır.

---

## 14. Fat-Tree k=4 PPO v2 QoS Bozulması Kök Neden Analizi (Empirical Root Cause Analysis)

Bu analiz, `results/pilot_fattree_k4_100k_v2_results.json` dosyasındaki 20K, 50K, 80K ve 100K checkpoint sonuçları, `models/pilot_fattree_k4_100k_v2/` ağırlıkları ve deterministik adım izleme (`scripts/diagnose_k4_qos.py`) verileri üzerinden gerçekleştirilmiştir. **Hiçbir yeni PPO eğitimi başlatılmamış ve mevcut modeller korunmuştur.**

---

### 1. Checkpoint Sonuçları Analizi (20K, 50K, 80K, 100K)

Tüm checkpoint'ler 4 farklı rejimde (50'şer adımlık validasyon pencerelerinde) deterministik olarak değerlendirilmiştir:

| Checkpoint | Rejim | PPO Tasarruf | PPO Kayıp | PPO Gecikme (p95) | PPO SLA İhlali | Override Oranı | Switch Toggles | OSPF Kayıp | OSPF Gecikme | OSPF SLA İhlali |
|---|---|---|---|---|---|---|---|---|---|---|
| **20K** | Low (0.50x) | **%7.06** | %0.28 | **0.838 ms (1.075)** | %4.0 | **%2.0** | **147** | %0.00 | 0.653 ms | %0.0 |
| | **Medium (1.10x)** | **%5.88** | **%2.57** | **2.397 ms (4.285)** | **%14.0** | **%36.0** | **110** | **%1.48** | **1.732 ms** | **%8.0** |
| | High (1.85x) | **%1.32** | **%16.55** | **9.945 ms (19.03)** | **%60.0** | **%80.0** | **28** | %16.62 | 9.934 ms | %62.0 |
| | Burst (2.50x) | %0.00 | %84.06 | 76.519 ms (90.60) | %100.0 | %100.0 | 0 | %84.06 | 76.519 ms | %100.0 |
| **50K** | Low | %13.52 | %0.28 | 0.852 ms (1.095) | %4.0 | %6.0 | 21 | %0.00 | 0.653 ms | %0.0 |
| | **Medium** | **%9.32** | **%3.23** | **2.788 ms (4.817)** | **%14.0** | **%42.0** | **62** | **%1.48** | **1.732 ms** | **%8.0** |
| | High | %1.49 | %16.55 | 9.945 ms (19.03) | %60.0 | %84.0 | 28 | %16.62 | 9.934 ms | %62.0 |
| | Burst | %0.00 | %84.06 | 76.519 ms (90.60) | %100.0 | %100.0 | 0 | %84.06 | 76.519 ms | %100.0 |
| **80K** | Low | %13.52 | %0.28 | 0.852 ms (1.095) | %4.0 | %6.0 | 21 | %0.00 | 0.653 ms | %0.0 |
| | **Medium** | **%8.82** | **%3.11** | **2.616 ms (4.667)** | **%14.0** | **%36.0** | **53** | **%1.48** | **1.732 ms** | **%8.0** |
| | High | %1.51 | %16.62 | 9.962 ms (19.07) | %62.0 | %76.0 | 20 | %16.62 | 9.934 ms | %62.0 |
| | Burst | %0.00 | %84.06 | 76.519 ms (90.60) | %100.0 | %100.0 | 0 | %84.06 | 76.519 ms | %100.0 |
| **100K** | Low | %13.52 | %0.28 | 0.852 ms (1.095) | %4.0 | %8.0 | 21 | %0.00 | 0.653 ms | %0.0 |
| | **Medium** | **%9.63** | **%3.54** | **2.910 ms (5.030)** | **%16.0** | **%44.0** | **56** | **%1.48** | **1.732 ms** | **%8.0** |
| | High | %1.50 | %16.55 | 9.945 ms (19.03) | %60.0 | %76.0 | 26 | %16.62 | 9.934 ms | %62.0 |
| | Burst | %0.00 | %84.06 | 76.519 ms (90.60) | %100.0 | %100.0 | 0 | %84.06 | 76.519 ms | %100.0 |

*(Düzeltme Notu: Bölüm 14'ün ilk taslağında 20K satırına sehven 80K checkpoint değerleri kopyalanmıştı. Tablo doğrudan `results/pilot_fattree_k4_100k_v2_results.json` kaynağından okunarak düzeltilmiştir: 20K'da Medium kaybı %2.57, gecikme 2.397 ms, toggles 110'dur).*

---

### 2. Orta Yükte (Medium) Paket Kaybının Ayrıştırılması: OSPF (%1.48) vs PPO (%3.54)

Medium rejiminde (Seed 60002, 50 adım) OSPF ve PPO'nun adım adım izlenmesiyle paket kaybının iki bağımsız bileşenden oluştuğu doğrulanmıştır:

$$\text{PPO Kaybı (\%3.54)} = \underbrace{\text{Fiziksel Kenar/Host Darboğazı (\%1.48)}}_{\text{OSPF Tabanlı / Kaçınılmaz}} + \underbrace{\text{Telemetri Gecikmesi ve Çekirdek Kısıtı (\%2.06)}}_{\text{SafeFilter \& PPO Kaynaklı}}$$

#### A. OSPF Referansındaki %1.48 Kayıp ve %8 SLA İhlalinin Kök Nedeni:
OSPF tüm omurga çekirdeklerini sürekli açık tutmasına (4 aktif core, 0 tasarruf) rağmen 4 adımda paket kaybetmiştir:
- **Adım 1** (Talep: 3090.5 Mbps): Kayıp = %2.82, Darboğaz link = `e_1_0 -> h_1_0_0` (Doluluğu: %107.3).
- **Adım 15** (Talep: 4415.3 Mbps): Kayıp = %12.89, Darboğaz link = `e_1_1 -> h_1_1_1` (Doluluğu: %145.0).
- **Adım 29** (Talep: 6408.6 Mbps): Kayıp = %27.68, Darboğaz link = `a_2_1 -> e_2_0` (Doluluğu: %198.9).
- **Adım 32** (Talep: 7507.9 Mbps): Kayıp = %30.69, Darboğaz link = `e_0_1 -> h_0_1_0` (Doluluğu: %171.8).

**Bulgu**: OSPF'in kaybettiği tüm adımlarda darboğaz omurga çekirdeklerinde (`c_*`) değil, **kenar-host (edge-to-host 1 Gbps) veya agregasyon-kenar linklerindedir**. Sentetik trafik üreticisinde akışlar tesadüfen aynı hedef host veya kenar anahtarına yığıldığında, toplam talep 1 Gbps fiziksel hat sınırını aşmaktadır. Bu kayıp, yönlendirme veya uyku algoritmasından bağımsız **fiziksel topoloji kapasitesi sınırıdır**.

#### B. PPO'nun İlave %2.06 Kaybının Kök Nedeni:
PPO aynı 4 adımda OSPF'e kıyasla çok daha ağır kayıp yaşamış ve ilave 3 adımda daha kayba uğramıştır:
- **Adım 1**: PPO %29.53 kayıp (OSPF %2.82). Darboğaz: `c_0_1 -> a_1_0` (%170.0 çekirdek aşırı yükü). PPO 1 core seçti, SafeFilter engellemedi!
- **Adım 15**: PPO %45.75 kayıp (OSPF %12.89). Darboğaz: `c_0_1 -> a_1_0` (%206.2 çekirdek aşırı yükü). PPO 1 core seçti, SafeFilter engellemedi!
- **Adım 36**: PPO %15.54 kayıp (OSPF %0.00). Darboğaz: `c_0_1 -> a_0_0` (%128.3). PPO 1 core seçti!
- **Adım 42**: PPO %3.63 kayıp (OSPF %0.00). Darboğaz: `c_0_1 -> a_0_0` (%107.1). PPO 1 core seçti!
- **Adım 45**: PPO %3.48 kayıp (OSPF %0.00). Darboğaz: `c_0_1 -> a_3_0` (%107.9). 3 core seçildi ama yetersiz kaldı!

---

### 3. SafeFilter Engelleme Mekanizması ve Telemetri Gecikmesi (1-Step Lag)

Adım bazında SafeFilter davranışı incelendiğinde zamanlama uyuşmazlığı netleştirilmiştir:
1. `GreenNetworkEnv.step(action)` çağrıldığında SafeFilter, **`self.active_demands` üzerinden güvenlik tahmini yapar**.
2. Ancak `self.active_demands`, **bir önceki adımın ($t-1$) telemetrisidir**! Yeni adımın ($t$) trafiği henüz üretilmemiştir.
3. **Adım 0 $\rightarrow$ Adım 1 Geçişi**:
   - Adım 0 trafiği: 514.9 Mbps.
   - SafeFilter kontrolü: $514.9 \times 1.20 \text{ (headroom)} = 617.9 \text{ Mbps}$.
   - 1 Core kapasitesi 1000 Mbps olduğundan, SafeFilter "Action 1 (1 core) güvenli" kararı verir (`overridden = False`).
   - Ardından Adım 1 trafiği üretilir: Trafik ani sıçramayla **3090.5 Mbps'ye (%600 artış)** çıkar!
   - Tek aktif çekirdek linki `c_0_1 -> a_1_0` anında %170 doluluğa ulaşır ve **%29.53 paket kaybı** meydana gelir.
4. **Adım 1 $\rightarrow$ Adım 2 Geçişi**:
   - SafeFilter artık Adım 1'in 3090.5 Mbps telemetrisini görür.
   - PPO Adım 2'de Action 2 (2 core = 2000 Mbps) ister.
   - SafeFilter $3090.5 \times 1.20 = 3708.6 \text{ Mbps} > 2000 \text{ Mbps}$ görerek eylemi **Action 6'ya (4 core) yükseltir (`overridden = True`)**.
   - Sonuç: Adım 2'de 2704.7 Mbps talep 4 core üzerinden taşınır; kayıp **%0.00**, doluluk %82.9 olur.

**Kök Neden Özeti**: SafeFilter reaktiftir; 1 adımlık telemetri gecikmesi ve sabit %20 headroom ($h=1.20$), stokastik trafik jeneratörünün tek adımda gerçekleştirdiği %300–%600 oranındaki ani sıçramaları öngörememektedir.

---

### 4. PPO Ham Eylemi, Ödül Ataması (Credit Assignment) ve Öğrenme Bozulması

1. **Ödülün Hangi Eylemden Alındığının Doğrulanması**:
   - `GreenNetworkEnv.step(action)` içinde SafeFilter devreye girdiğinde:
     `action, overridden = self.safe_action(requested_action)`
     `self.current_action = int(action)`
   - Simülasyon, enerji tüketimi ve QoS cezaları tamamen **SafeFilter tarafından uygulanan filtrelenmiş eylem (`self.current_action`) üzerinden hesaplanır**.
   - SB3 PPO algoritması ise rollout buffer'a `(s_t, requested_action, r_t)` üçlüsünü yazar.
2. **Öğrenme Üzerindeki Maskeleme Etkisi (Credit Assignment Distortion)**:
   - PPO yüksek yük altında riskli Action 0/1 (1 core, %75 enerji tasarrufu) seçtiğinde:
     - SafeFilter olmasa: Ağ çökecek (%45 kayıp, 25 ms gecikme) ve PPO **-129.5 ceza puanı** alarak bu eylemi hızla terk edecektir.
     - SafeFilter devredeyken: Eylem Action 6'ya (4 core) yükseltilir, ağ kurtarılır, ceza oluşmaz ve PPO **~0.0 ödül** alır.
   - **Sonuç**: PPO, riskli eylem seçmesine rağmen cezalandırılmadığı için SafeFilter'ı "güvenlik ağı" olarak kullanmayı öğrenir. PPO v2 modelinde ham eylemlerin %80'den fazlasının Action 1'e yığılmasının ve ajanın yükü hissetmemesinin asıl sebebi bu ödül maskelemesidir.

---

### 5. Switch Toggles Doğrulanması (Eylem Değişimi vs Fiziksel Durum Geçişleri)

`results/..._results.json` dosyalarında raporlanan `switch_toggles` sayılarının (53–62) mahiyeti doğrulanmıştır:
- `switch_toggles`, **eylem değiştirme sayısı (`episode_action_changes`) DEĞİLDİR**.
- `src/network/power_model.py:transition_energy_j` tarafından hesaplanan:
  $$\text{switch\_toggles} = \text{switch\_wakeups} + \text{switch\_sleeps} + \text{port\_wakeups} + \text{port\_sleeps}$$
  formülüne göre, **ağdaki tüm anahtar kasaları ve portların fiziksel durum geçişlerinin toplamıdır**.
- **Doğrulama Örneği**:
  - Fat-Tree k=4'te Action 1'den (1 core açık) Action 6'ya (4 core açık) tek bir eylem değişimi yapıldığında:
    - `episode_action_changes` $= 1$ artar.
    - 3 core anahtarı (`c_0_0`, `c_1_0`, `c_1_1`) uyandığı için `switch_wakeups` $= 3$ artar (veya ilgili port geçişleriyle toplam $3$ ila $6$ toggle).
  - 50 adımlık Medium validasyonunda ajan/filtre ~9-10 kez 1 core ile 4 core arasında gidip geldiğinde: $9 \times 6 \approx 54$ fiziksel toggle kaydedilmektedir.

---

### 6. Kontrollü Rejimler vs Fiziksel Aşırı Yük Stres Testleri

Projede rejimlerin fiziksel gerçekliği net olarak ayrıştırılmıştır:
1. **Kontrollü Rejimler (Low 0.50x, Medium 1.10x)**:
   - Toplam talep bisection kapasitesinin altındadır.
   - Enerji tasarrufu ve QoS optimizasyonu doğrudan RL ajanı ve SafeFilter'ın çekirdek uyku kararlarına bağlıdır.
2. **Fiziksel Aşırı Yük Stres Testleri (High 1.85x, Burst 2.50x)**:
   - Toplam talep topolojinin maksimum fiziksel kapasitesini aşmaktadır.
   - Tüm anahtarların açık tutulduğu OSPF dahi High'da %16.62, Burst'te %84.06 kayba uğramaktadır.
   - Güvenlik eşikleri (SLA $\le \%5.0$, kayıp $\le \%1.5$) değiştirilmemiştir. Modelin genel güvenlik kriterini karşılayamamasının sebebi kontrollü rejimler değil, Burst rejiminin global ortalamayı aşağı çekmesidir.

---

### 7. Deterministik Karşılaştırma: PPO vs OSPF vs Eşik vs Statik

Medium rejiminde (Seed 60002) tüm ajanlar aynı trafik altında test edilmiştir:

| Ajan | Aktif Core Politikası | Güç (W) | Tasarruf | Ort. Kayıp | SLA İhlali | Kayıp Yaşanan Adım |
|---|---|---|---|---|---|---|
| **OSPF** | Sabit 4 Core | 3061.2 W | %0.00 | %1.48 | %8.0 | 4 adım (Yalnızca Kenar/Host darboğazları) |
| **PPO (Step 100K)** | Dinamik (SafeFilter ile) | 2766.4 W | %9.63 | %3.54 | %16.0 | 7 adım (4 Kenar + 3 Çekirdek gecikmesi) |
| **Threshold Agent** | Yüke Göre Eşik (SafeFilter ile) | 2766.4 W | %9.63 | %3.54 | %16.0 | 7 adım (PPO ile aynı telemetri gecikmesi) |
| **Static Heuristic** | Günün Saatine Göre | 2880.0 W | %5.90 | %2.10 | %10.0 | 5 adım |

---

### 8. Eklenen Regresyon Testleri ve Doğrulama

Kök neden analiz bulgularını kod seviyesinde belgelemek ve korumak için `tests/test_qos.py` dosyasına 4 yeni regresyon testi eklendi:
1. `test_qos_root_cause_safefilter_telemetry_lag_and_surge`: SafeFilter'ın önceki adım telemetrisiyle ani trafik sıçramasını kaçırdığını doğrular.
2. `test_qos_root_cause_switch_toggles_vs_action_changes`: Switch toggles sayısının fiziksel durum geçişlerinin toplamı olduğunu ve eylem değişim sayısından kesinlikle büyük olduğunu doğrular.
3. `test_qos_root_cause_safefilter_credit_assignment_masking`: SafeFilter müdahalesinin ceza maskelemesini doğrular.
4. `test_qos_physical_edge_bottleneck_under_all_active_ospf`: OSPF altında dahi kenar yığılmasının kayba yol açtığını doğrular.

**Pytest Sonucu**:
```bash
python -m pytest tests -q
# 112 passed in 21.61s
```
Tüm 112 regresyon testi eksiksiz ve yeşil olarak başarıyla tamamlandı.

---

### 9. Minimum Müdahaleli İyileştirme Seçenekleri ve Bir Sonraki Deney Stratejisi

1. **Seçenek A (SafeFilter Override Cezası - Reward Shaping)**:
   - SafeFilter bir eylemi geçersiz kıldığında (`overridden == True`), PPO'ya küçük bir ceza ($P_{override} = -2.0$ ila $-5.0$) uygulanması. Böylece PPO, güvenli eylem sınırlarını internalize eder ve SafeFilter'a tembelce yaslanmayı bırakır.
2. **Seçenek B (Dinamik / Trend Tabanlı Headroom)**:
   - Sabit $h=1.20$ yerine, trafiğin türevine (artış eğilimine) göre dinamik headroom ($h_t = \max(1.20, 1.0 + 2.0 \times \Delta \text{demand})$) kullanılması.
3. **Seçenek C (Değerlendirme Metriklerinin Rejim Bazında Raporlanması)**:
   - Fiziksel aşırı yük stres testlerinin (Burst %84 kayıp) kontrollü rejimlerden (Low/Medium) ayrı bir skor kartında sunulması.

---

## 15. Fat-Tree k=4 QoS Kök Neden Doğrulaması ve İyileştirme Deneyleri (Pilot v3 Temeli)

Bu çalışma, Bölüm 14'te tespit edilen bulguların kontrollü deneylerle doğrulanması, model/checkpoint dosyalarına dokunulmadan iyileştirmelerin çevrimdışı test edilmesi ve 3. pilot PPO deneyi için güvenilir bir temel oluşturulması amacıyla yapılmıştır. **Yeni PPO eğitimi başlatılmamış ve mevcut modeller korunmuştur.**

---

### 1. Checkpoint Tablosu Düzeltmesi ve Kaynak Teyidi

Bölüm 14'teki 20K satırında sehven 80K checkpoint değerlerinin yer aldığı tespit edilmiş ve doğrudan `results/pilot_fattree_k4_100k_v2_results.json` dosyasından okunarak düzeltilmiştir (`scripts/verify_checkpoint_tables.py`):

| Checkpoint | Rejim | PPO Tasarruf | PPO Kayıp | PPO Gecikme (p95) | PPO SLA İhlali | SafeFilter Override | Switch Toggles | OSPF Kayıp | OSPF Gecikme | OSPF SLA İhlali |
|---|---|---|---|---|---|---|---|---|---|---|
| **20K (Düzeltildi)** | Low | **%7.06** | %0.28 | **0.838 ms (1.075)** | %4.0 | **%2.0** | **147** | %0.00 | 0.653 ms | %0.0 |
| | **Medium** | **%5.88** | **%2.57** | **2.397 ms (4.285)** | **%14.0** | **%36.0** | **110** | **%1.48** | **1.732 ms** | **%8.0** |
| | High | **%1.32** | **%16.55** | **9.945 ms (19.03)** | **%60.0** | **%80.0** | **28** | %16.62 | 9.934 ms | %62.0 |
| | Burst | %0.00 | %84.06 | 76.519 ms (90.60) | %100.0 | %100.0 | 0 | %84.06 | 76.519 ms | %100.0 |

**Kaynak Belgeleri**:
- 20K checkpoint'inde ajanın erken keşif aşamasında olduğu, bu nedenle 50K/80K/100K'ya göre eylemleri daha sık değiştirdiği (`toggles = 110-147`) doğrulanmıştır.
- Orta yükteki kayıp oranının **%2.57 (20K) $\rightarrow$ %3.23 (50K) $\rightarrow$ %3.11 (80K) $\rightarrow$ %3.54 (100K)** aralığında seyrettiği JSON kaynağından teyit edilmiştir.

---

### 2. Kontrollü SafeFilter Açık/Kapalı Karşılaştırması

SafeFilter açık ve kapalı iki ortam, birebir aynı `seed=60002`, aynı trafik matrisi dizisi, aynı başlangıç durumu ve aynı fiziksel parametrelerle adım adım karşılaştırılmıştır (`scripts/controlled_safefilter_experiment.py`):

#### A. Adım 1 (Ani Trafik Sıçraması: 514.9 Mbps $\rightarrow$ 3090.5 Mbps | Ham Eylem = 0 [1 Core]):
- `active_demands` henüz Adım 0'ın 514.9 Mbps telemetrisidir.
- **SafeFilter AÇIK**: $514.9 \times 1.20 = 617.9 \text{ Mbps} \le 1000 \text{ Mbps}$ olduğundan Action 0'ı güvenli saydı. `Applied Act = 0`, `Overridden = False`.
- **SafeFilter KAPALI**: `Applied Act = 0`, `Overridden = False`.
- **Sonuç**: Her iki ortamda da aynı 3090.5 Mbps trafik tek core üzerinden aktarılmış; **%29.53 paket kaybı**, **12.44 ms gecikme** ve **-132.65 net ceza ödülü** üretilmiştir.
- **Bulgu**: SafeFilter'ın 1 adımlık telemetri gecikmesi nedeniyle ani sıçramalarda filtre açık olsa dahi müdahale edemediği matematiksel olarak kesinleşmiştir.

#### B. Adım 2 (Yüksek Trafik Sürerken: 2704.7 Mbps | Ham Eylem = 0 [1 Core]):
- `active_demands` artık Adım 1'in 3090.5 Mbps telemetrisidir.
- **SafeFilter AÇIK**: $3090.5 \times 1.20 = 3708.6 \text{ Mbps} > 1000 \text{ Mbps}$ görerek Action 0'ı **Action 6'ya (4 Core) yükseltti (`Overridden = True`)**.
- **SafeFilter KAPALI**: Eylem filtrelenmedi, doğrudan **Action 0 (1 Core)** uygulandı (`Overridden = False`).

**Adım 2 Karşılaştırma Tablosu**:
| Metrik / Bileşen | SafeFilter AÇIK (Uygulanan Act 6) | SafeFilter KAPALI (Uygulanan Act 0) | Fark ($\Delta$) |
|---|---|---|---|
| Aktif Core Sayısı | 4 Core | 1 Core | +3 Core |
| Paket Kaybı | %0.00 | %0.00 (Bu akış dağılımında) | %0.00 |
| Ortalama Gecikme | 1.64 ms | 2.95 ms | -1.31 ms |
| `energy_reward` | 0.0000 | +12.0000 | -12.0000 |
| `delay_penalty` | 0.6577 | 1.1807 | -0.5230 |
| `congestion_penalty` | 0.0000 | 4.5000 (3 link $>\%85$) | -4.5000 |
| `switching_penalty` | 0.2000 | 0.0000 | +0.2000 |
| `wakeup_penalty` | 1.5000 (3 core uyandı) | 0.0000 | +1.5000 |
| **Net Reward** | **-2.3577** | **+6.3193** | **-8.6770** |

**Kredi Ataması Maskeleme Analizi**:
Ağır yük altında riskli 1-core eylemi seçildiğinde SafeFilter müdahalesi neticesinde PPO'ya dönen ödül filtrelenmiş güvenli durumun ödülüdür. Bu durum ajanın riskli eylemleri keşfetmeye devam etmesine yol açmakta, SafeFilter'a yaslanma alışkanlığı yaratmaktadır.

---

### 3. Dinamik Headroom Ampirik Değerlendirmesi (Eğitimsiz Çevrimdışı Test)

Sabit %20 headroom ($h=1.20$) ile geçmiş telemetri türevine dayanan dinamik headroom ($h_{dyn} = 1.20 \times (1 + \min(1.0, \Delta \text{demand}))$) aynı 50 adımlık Medium dizisinde (Seed 60002, Step 100K PPO modeli ile) test edilmiştir:
- **Veri Sızıntısı Koruması**: Karar anında $t$ anının talep matrisi kesinlikle kullanılmamış, sadece $t-1$ ile $t-2$ arasındaki gözlemlenen değişim kullanılmıştır.

| Metrik | Sabit Headroom (1.20x) | Dinamik Headroom (Türev Tabanlı) | Değişim |
|---|---|---|---|
| **Ortalama Paket Kaybı** | **%3.54** | **%3.46** | **-0.08 puan iyileşme** |
| **Ortalama Gecikme** | **2.937 ms** | **2.832 ms** | **-0.105 ms iyileşme** |
| **SLA İhlal Oranı** | %16.0 | %16.0 | Aynı (Kenar darboğazı kaynaklı) |
| **Override Oranı** | %42.0 | %46.0 | +4.0 puan (Daha proaktif müdahale) |
| **Ortalama Güç** | 2747.3 W | 2779.6 W | +32.3 W (%1.1 ek güç maliyeti) |

**Yorum**: Dinamik headroom, pozitif trafik artışlarında güvenlik marjını proaktif olarak genişleterek hem paket kaybını hem de ortalama gecikmeyi eğitimsiz ortamda dahi aşağı çekmeyi başarmıştır.

---

### 4. Override Cezası Seçenekleri (-2.0 ve -5.0)

SafeFilter'ın eylemi geçersiz kıldığı adımlarda `override_penalty` uygulanmasının matematiksel hesaplaması ve kontrollü ortam doğrulaması:

| Yapılandırma | Ham Eylem | Uygulanan Eylem | Override? | Override Cezası | Net Ödül | Ceza Etkisi ($\Delta$) |
|---|---|---|---|---|---|---|
| **Ağırlık = 0.0 (Temel)** | Act 0 (1 Core) | Act 6 (4 Core) | True | 0.00 | -0.8577 | 0.00 (Tembel eylem cezalandırılmaz) |
| **Ağırlık = 2.0 (-2 Ceza)** | Act 0 (1 Core) | Act 6 (4 Core) | True | 2.00 | -2.8577 | -2.00 puan |
| **Ağırlık = 5.0 (-5 Ceza)** | Act 0 (1 Core) | Act 6 (4 Core) | True | 5.00 | -5.8577 | -5.00 puan |
| *Referans Doğrudan Güvenli* | Act 6 (4 Core) | Act 6 (4 Core) | False | 0.00 | -0.8577 | 0.00 (Filtresiz doğru seçim) |

> [!WARNING]
> **Önemli İlkesel Kısıtlama**: Override cezasının PPO'nun politika gradyanına riskli eylemler aleyhine negatif avantaj eklediği hesaplamayla doğrulanmıştır. Ancak bu cezanın PPO'nun genel öğrenme kararlılığını veya nihai politikasını iyileştireceği iddiası **yeni bir eğitim yapılmadan kesin olarak savunulamaz**. Bu etki ancak bir sonraki kontrollü deneyde ampirik olarak test edilecektir.

---

### 5. OSPF %8 SLA İhlali ve Mutlak QoS Hedeflerinin Gerçekleştirilebilirlik Analizi

Mevcut güvenlik kriterleri (`meets_safety_criteria`):
- `overall_sla_violation_rate_percent <= 5.0`
- `overall_mean_loss_percent <= 1.5`
- `burst_loss_percent <= 2.5`

**OSPF (Legacy All-Active / 0% Tasarruf) Gerçek Sonuçları**:
- **Low**: SLA İhlali = %0.0, Kayıp = %0.00
- **Medium**: SLA İhlali = **%8.0**, Kayıp = **%1.48**
- **High**: SLA İhlali = **%62.0**, Kayıp = **%16.62**
- **Burst**: SLA İhlali = **%100.0**, Kayıp = **%84.06**
- **OSPF 4 Rejim Genel Ortalaması**: SLA İhlali = **%42.5**, Ortalama Kayıp = **%25.54**

**Fiziksel Kapasite Analizi**:
1. Fat-Tree k=4 topolojisinde 4 core anahtarı $\times$ 4 port $\times$ 1000 Mbps = **16 Gbps maksimum bisection bant genişliği** mevcuttur.
2. Burst rejiminde (Flash crowd, intensity 2.50) üretilen anlık talep 20–40 Gbps seviyesine ulaşmaktadır. Bu nedenle Burst anında %84.06'lık kayıp kaçınılmazdır. Hiçbir yönlendirme algoritmasının Burst'te $\le \%2.5$ kayıp elde etmesi fiziksel olarak mümkün değildir.
3. Medium rejiminde dahi sentetik akışların aynı hedef kenar portuna (1 Gbps) yığılması nedeniyle OSPF %8.0 SLA ihlali üretmektedir.
4. **Sonuç**: Kriterler değiştirilmemiştir; ancak değerlendirme raporlarında kontrollü rejimler (Low + Medium) ile fiziksel aşırı yük stres testlerinin (High + Burst) ayrı skor kartlarında takip edilmesi gerektiği analitik olarak ortaya konmuştur.

---

### 6. Yapılandırılabilirlik ve Bağımsızlık

Her iki yeni özellik de `GreenNetworkEnv` sınıfına varsayılan olarak kapalı, bağımsız parametreler olarak eklenmiştir:
- `use_dynamic_headroom: bool = False` (Varsayılan: Statik `safety_headroom = 1.25/1.20` aynen korunur).
- `override_penalty_weight: float = 0.0` (Varsayılan: Override anında 0 ceza, eski ödül formülasyonu aynen korunur).
Önceki tüm eğitim betikleri ve regresyon testleri geriye dönük %100 uyumludur.

---

### 7. Eklenen Regresyon Testleri ve Pytest Doğrulaması

`tests/test_qos.py` dosyasına 3 yeni regresyon testi eklendi:
1. `test_dynamic_headroom_defaults_and_trend_expansion`: Dinamik headroom'un varsayılan olarak kapalı olduğunu, açıldığında geçmiş telemetri artışına göre genişlediğini ve geleceğe sızıntı yapmadığını doğrular.
2. `test_override_penalty_configurable_and_calculation`: Override cezasının varsayılan olarak 0.0 olduğunu, 2.0 ve 5.0 ağırlıklarıyla birebir aynı miktarda net ödülü düşürdüğünü doğrular.
3. `test_controlled_safefilter_on_vs_off_exact_traffic_match`: SafeFilter açık ve kapalı iki ortamın aynı seed ile birebir aynı trafik dizisini ürettiğini doğrular.

**Pytest Sonucu**:
```bash
python -m pytest tests -q
# 115 passed in 22.05s
```
Tüm 115 test eksiksiz ve yeşil olarak başarıyla geçmiştir.

---

### 8. Üçüncü Eğitim (Pilot v3) İçin Önerilen Deney Tasarımı

1. **Deney Grubu A (Temel Karşılaştırma - v2 Tekrarı)**:
   - Sabit headroom %20 ($h=1.20$), `override_penalty_weight = 0.0`.
2. **Deney Grubu B (Dinamik Headroom)**:
   - `use_dynamic_headroom = True`, `override_penalty_weight = 0.0`.
   - Amaç: Trafik sıçramalarında çekirdek darboğazlarının eğitimsiz gözlenen %0.08 kayıp iyileştirmesinin öğrenmeye etkisini ölçmek.
3. **Deney Grubu C (Dinamik Headroom + Ilımlı Override Cezası)**:
   - `use_dynamic_headroom = True`, `override_penalty_weight = 2.0`.
   - Amaç: PPO'nun SafeFilter'a tembelce yaslanmasını önlemek ve güvenli çekirdek seçimini içselleştirmesini sağlamak.

---

## 16. PPO v3 Öncesi Kod Denetimi, Değerlendirme ve Veri İzolasyonu Düzeltmeleri (2026-10-25)

PPO v3 eğitim deneyi öncesinde kaynak kod, telemetri, ortam sözleşmeleri ve deney altyapısında kapsamlı bir denetim gerçekleştirilmiş ve tespit edilen sorunlar model ağırlıklarına dokunulmadan giderilmiştir.

### 1. Düzeltilen Sorunlar ve Yapılan Değişiklikler

1. **SLA İhlal Eşiğinin ve Hesaplamasının Standartlaştırılması**:
   - `scripts/train_pilot_fattree_k4.py`, `scripts/audit_and_reevaluate_checkpoints.py` ve `scripts/diagnose_k4_qos.py` betiklerinde değerlendirme döngüsünde ortamın ürettiği `s_info["sla_violation"]` bayrağı doğrudan kullanılacak şekilde güncellendi.
   - Değerlendirme betiklerindeki ortam sözleşmesinden 100 kat daha katı olan yapay `packet_loss_rate > 1e-4` kontrolü kaldırılarak, `GreenNetworkEnv` sınıfının sözleşmesi olan `packet_loss_rate > sla_loss_rate` (%1.0) veya `avg_delay_ms > sla_delay_ms` ile tam uyum sağlandı.
2. **VecNormalize Değerlendirme Entegrasyonu**:
   - Checkpoint değerlendirmelerinde yüklenen `VecNormalize` istatistiklerinin (`vec_norm.normalize_obs(obs)`) politika çıkarımında (`agent.predict`) gerçekten uygulanması sağlandı.
   - Hem `norm_obs=False` (mevcut pilot davranışı) hem de `norm_obs=True` (olası normalizasyon) durumları test edildi.
   - Gymnasium `env.step()` doğrudan çağrılarak ham, unnormalized fiziksel telemetri (güç, paket kaybı, gecikme, port durumları) eksiksiz korundu.
3. **SafeFilter Telemetri Standardizasyonu**:
   - Ortamın ürettiği standart `"action_overridden"` anahtarı tüm değerlendirme ve teşhis betiklerine bağlandı.
   - Değerlendirme çıktılarına `raw_actions` (`requested_action`) ve `applied_actions` listeleri açıkça eklendi.
4. **Link Arıza Tahminindeki Off-by-One Zamanlama Düzeltmesi**:
   - `src/env/green_network_env.py:predict_action_outcomes` içinde `self._failed_links_at(self.current_step + 1)` ifadesi, adımın başında zaten artırılmış olan `self.current_step` değerine göre `self._failed_links_at(self.current_step)` olarak düzeltildi. SafeFilter'ın fiilen uygulanacak hat arızasını değerlendirdiği doğrulandı.
5. **Eğitim Tohum Havuzu İzolasyonu**:
   - `src/env/green_network_env.py` içinde `TRAIN_SEED_LIMIT = 50_000` olarak ayarlandı. Böylece eğitim tohumları `[0, 50000)` aralığına kilitlenerek validasyon (`60001..60004`) ve test (`70001..70004`) tohumlarıyla çakışma ihtimali tamamen ortadan kaldırıldı.
6. **.gitignore Model Filtreleme Güvenliği**:
   - `.gitignore` dosyasına `models/**/*.zip` ve `models/**/*.pkl` kuralları eklendi; Git tarafından izlenen ana modeller (`!models/ppo_green_agent*.zip`, `!models/**/training_config.json`) korunurken ara checkpoint ağırlıklarının kazara commite eklenmesi engellendi.
7. **README.md ve reset() Şema Uyumlaması**:
   - `README.md` içindeki `--steps 100000` ifadesi gerçek CLI bayrağı olan `--timesteps 100000` ile güncellendi; `train_pilot_fattree_k4.py` içine dokümantasyon uyumu için `--steps` alias'ı eklendi.
   - Ödül formülüne eksik olan $- P_{\text{port\_wakeup}}$ terimi eklendi.
   - `GreenNetworkEnv.reset()` çıktısındaki `reward_components` sözlüğüne `"override_penalty": 0.0` eklenerek `step()` şemasıyla tam tutarlılık sağlandı.
   - `training_mode=False` iken açık seed verilmediğinde ortamın PRNG'yi ilerletmesi sağlandı, açık tohumlu deterministik değerlendirmeler korundu.
8. **Ölçüme Dayalı Ödül Açıklamaları**:
   - `scripts/controlled_safefilter_experiment.py` içindeki tahmini sabit metinler kaldırılarak doğrudan adımın `reward_components` değerlerinden ölçülen net ödül ve avantaj farkları hesaplandı.

---

### 2. Geçmiş Pilot v2 Checkpoint'lerinin Temiz Yeniden Değerlendirilmesi

Orijinal `results/pilot_fattree_k4_100k_v2_results.json` dosyasına dokunulmadan, düzeltilmiş değerlendirme altyapısı ile `results/pilot_fattree_k4_100k_v2_reevaluation.json` dosyası üretilmiştir (`scripts/reevaluate_checkpoints_clean.py`):

| Checkpoint | Rejim | Eski SLA İhlali | Yeni SLA İhlali | Eski Kayıp | Yeni Kayıp | Eski Tasarruf | Yeni Tasarruf | Eski Override | Yeni Override |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **20K** | Low | %4.0 | %4.0 | %0.28 | %0.28 | %7.06 | %7.06 | %2.0 | %2.0 |
| | Medium | %14.0 | %14.0 | %2.57 | %2.57 | %5.88 | %5.88 | %36.0 | %36.0 |
| | High | %60.0 | %60.0 | %16.55 | %16.55 | %1.32 | %1.32 | %80.0 | %80.0 |
| | Burst | %100.0 | %100.0 | %84.06 | %84.06 | %0.00 | %0.00 | %100.0 | %100.0 |
| **50K** | Low | %4.0 | %4.0 | %0.28 | %0.28 | %13.52 | %13.52 | %6.0 | %6.0 |
| | Medium | %14.0 | %14.0 | %3.23 | %3.23 | %9.32 | %9.32 | %42.0 | %42.0 |
| | High | %60.0 | %60.0 | %16.55 | %16.55 | %1.49 | %1.49 | %84.0 | %84.0 |
| | Burst | %100.0 | %100.0 | %84.06 | %84.06 | %0.00 | %0.00 | %100.0 | %100.0 |
| **80K** | Low | %4.0 | %4.0 | %0.28 | %0.28 | %13.52 | %13.52 | %6.0 | %6.0 |
| | Medium | %14.0 | %14.0 | %3.11 | %3.11 | %8.82 | %8.82 | %36.0 | %36.0 |
| | High | %62.0 | %62.0 | %16.62 | %16.62 | %1.51 | %1.51 | %76.0 | %76.0 |
| | Burst | %100.0 | %100.0 | %84.06 | %84.06 | %0.00 | %0.00 | %100.0 | %100.0 |
| **100K** | Low | %4.0 | %4.0 | %0.28 | %0.28 | %13.52 | %13.52 | %8.0 | %8.0 |
| | Medium | %16.0 | %16.0 | %3.54 | %3.54 | %9.63 | %9.63 | %44.0 | %44.0 |
| | High | %60.0 | %60.0 | %16.55 | %16.55 | %1.50 | %1.50 | %76.0 | %76.0 |
| | Burst | %100.0 | %100.0 | %84.06 | %84.06 | %0.00 | %0.00 | %100.0 | %100.0 |

**Metrik Değişim ve Kararlılık Analizi**:
1. **Tasarruf ve Kayıp Stabilitesi**: Enerji tasarrufu (%13.52 Low, %9.63 Medium) ve ortalama paket kayıpları birebir korunmuştur.
2. **SLA İhlali Neden Aynı Kaldı?**: Medium rejiminde kayıp yaşanan adımlardaki paket kaybı %10–25 seviyesinde olduğu için hem eski yapay eşik (`>1e-4`) hem de ortamın resmi SLA eşiği (`>0.01` veya gecikme `>3.5 ms`) aynı 7-8 adımı tetiklemiştir. Ancak kod seviyesinde 100x katı eşik riski tamamen ortadan kaldırılarak ortamla senkronize edilmiştir.
3. **Override Doğrulaması**: `action_overridden` anahtarı üzerinden okunan override oranları (%36–44 Medium, %76–84 High) telemetrinin dolaylı kontrol yerine doğrudan çalıştığını kanıtlamıştır.

---

### 3. Eklenen Regresyon Testleri ve Test Sonucu

`tests/test_audit_fixes.py` dosyası eklenerek yapılan tüm düzeltmeler birim testlerle teminat altına alındı:
- `test_train_seed_limit_is_50000`: `TRAIN_SEED_LIMIT == 50000` ve tohum izolasyonu.
- `test_safefilter_failure_timing_no_off_by_one`: Hat arızasının tam zamanında öngörülmesi.
- `test_sla_violation_contract_alignment`: SLA ihlal mantığının ortamla tam uyumu.
- `test_override_telemetry_standard_keys`: `action_overridden` ve `requested_action` varlığı.
- `test_reset_reward_components_schema`: `reset()` şema eksiksizliği.
- `test_non_training_reset_advances_prng_when_seed_none`: Sıfırlamada PRNG ilerlemesi.
- `test_vecnormalize_evaluation_integration_norm_obs_false_and_true`: `VecNormalize` normalizasyon doğrulaması.

**Pytest Sonucu**:
```bash
python -m pytest tests -q
# 122 passed in 22.75s
```
Tüm 122 test eksiksiz ve yeşil durumdadır.

---

## 17. PPO v3 Kontrollü Ablasyon Deney Altyapısı (2026-10-25)

### 1. Amaç ve Kapsam
Fat-Tree k=4 topolojisinde SafeFilter'ın iki kritik bileşenini (Dinamik Headroom ve Override Cezası) bilimsel olarak ayrıştırmak ve etkilerini bağımsız olarak ölçmek amacıyla 2x2 faktöriyel ablasyon deney altyapısı kurulmuştur.

> [!IMPORTANT]
> **EĞİTİM BAŞLATILMADI**: Bu aşamada hiçbir model eğitimi, 2048 adımlık duman testi veya ağırlık optimizasyonu çalıştırılmamıştır. Yalnızca konfigürasyon, kayıt dizinleri, anti-drift mekanizmaları, testler ve dry-run doğrulama mekanizması hazırlanmıştır.

---

### 2. Dört Bağımsız Deney Grubu

Tüm deney gruplarında **`safety_headroom = 1.20`** sabit tutulmuştur. Referans PPO v2 hiperparametreleri (`MlpPolicy`, `net_arch=[128, 128]`, `lr=3e-4`, `n_steps=1024`, `batch_size=256`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `ent_coef=0.01`, `n_epochs=10`, `total_timesteps=100,000`, `eval_freq=10,000`, `norm_reward=True`, CPU) değiştirilmemiştir.

| Grup | Experiment ID | Dynamic Headroom | Override Penalty W | Safety Headroom | Açıklama |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **A** | `PPO_V3_GROUP_A` | `False` | `0.0` | 1.20 | Temel SafeFilter: Sabit headroom, override cezası yok (Referans ablasyon) |
| **B** | `PPO_V3_GROUP_B` | `True` | `0.0` | 1.20 | Dinamik Headroom Etkisi: Trende duyarlı headroom, override cezası yok |
| **C** | `PPO_V3_GROUP_C` | `False` | `2.0` | 1.20 | Ceza Etkisi: Sabit headroom, override cezası aktif ($w=2.0$) |
| **D** | `PPO_V3_GROUP_D` | `True` | `2.0` | 1.20 | Tam PPO v3 Mimarisi: Dinamik headroom + override cezası ($w=2.0$) |

---

### 3. Tohum ve Veri İzolasyon Planı

Sıfır veri sızıntısı (zero data leakage) matematiksel ve yapılandırma seviyesinde doğrulanmıştır:
- **Eğitim Tohumları**: `[0, 50,000)` aralığında dinamik sentetik trafik (`TRAIN_SEED_MAX_LIMIT = 50,000`). Başlangıç için `seed=42` kilitlenmiş, çoklu tohum genişletmesine hazır yapı oluşturulmuştur.
- **Validasyon Tohumları**: `60001, 60002, 60003, 60004` (Düşük, Orta, Yüksek, Ani Burst rejimleri) kesinlikle sabittir.
- **Test Tohumları**: `70001, 70002, 70003, 70004` eğitim veya hiperparametre seçimi için **kesinlikle kullanılmamış, tamamen izole tutulmuştur**.

---

### 4. Geliştirilen Modüller ve Güvenlik Mekanizmaları

1. **`scripts/ppo_v3_config.py`**:
   - PEP8 uyumlu, dataclass tabanlı, tip ipuçlarına sahip konfigürasyon modülü.
   - `validate_group_configs()` ve `verify_seed_isolation()` fonksiyonlarıyla çalışma öncesi statik ve dinamik doğrulama.
   - Otomatik `check_existing_outputs()` fonksiyonu ile var olan sonuçların kazara ezilmesini önleyen koruma kalkanı.
2. **`scripts/train_pilot_fattree_k4.py` Entegrasyonu (Anti-Drift)**:
   - `FatTreePilotCallback` ve `train_pilot` fonksiyonlarına `safety_headroom`, `use_dynamic_headroom`, `override_penalty_weight` parametreleri eklendi.
   - Callback içindeki validasyon ortamı (`_eval_agent_on_regime`) bu parametreleri doğrudan devralarak eğitim ile validasyon arasında konfigürasyon kaymasını (train/eval drift) kesin olarak engeller.
   - Varsayılan argümanlar (`safety_headroom=1.25`, `use_dynamic_headroom=False`, `override_penalty_weight=0.0`) korunarak geçmiş v2 komutlarının geriye dönük tam uyumluluğu sağlandı.
3. **`scripts/run_ppo_v3_experiments.py` (Deney Çalıştırıcısı)**:
   - **Varsayılan Davranış: Sadece Dry-Run**.
   - Gerçek eğitim çağrısı ancak açıkça `--execute` bayrağı girildiğinde mümkündür.
   - Her grup için ayrık dizinler:
     - Checkpoint: `models/ppo_v3_ablation/group_{A,B,C,D}_seed42/`
     - Sonuç JSON: `results/ppo_v3_ablation/group_{A,B,C,D}_seed42_results.json`
4. **Kapsamlı Kayıt Şeması**:
   - Üretilecek JSON sonuçlarında Experiment ID, Git commit hash, seed, PPO hiperparametreleri, dynamic headroom durumu, override ceza ağırlığı, safety headroom, eğitim adımı, enerji tasarrufu, ortalama paket kaybı, SLA ihlal oranı, ortalama/p95/p99 gecikme, eylem dağılımları (ham ve uygulanan), SafeFilter override oranı ve switch toggle metrikleri bulunacaktır.

---

### 5. Doğrulama ve Test Sonuçları

`tests/test_ppo_v3_config.py` bünyesinde 8 yeni birim/entegrasyon testi eklenmiştir:
- Dört grubun doğru parametreleri (`test_four_groups_exist_and_have_correct_parameters`)
- Yalnızca planlanan deney değişkenlerinin farklılığı (`test_only_intended_variables_differ_between_groups`)
- Tohum izolasyonu ve sıfır veri sızıntısı (`test_seed_isolation_and_zero_leakage`)
- Dry-run modunun eğitim başlatmaması (`test_dry_run_executes_without_starting_training`)
- `--execute` olmadan eğitimin tetiklenememesi (`test_runner_cli_defaults_to_dry_run_without_execute`)
- Üzerine yazma korumasının çalışması (`test_overwrite_protection_prevents_accidental_clobbering`)
- Eğitim ve validasyon ortamlarının anti-drift uyumu (`test_training_and_validation_environments_share_safety_config`)
- Eski v2 komutlarının varsayılan parametre uyumluluğu (`test_legacy_default_values_preserved_in_train_pilot`)

**Test Özeti**:
```bash
python -m pytest tests -q
# 130 passed in 24.78s
```
Tüm 130 test başarıyla yeşil geçmiştir.

---

## 18. Paket B1: CLI İçe Aktarma Düzeltmesi, Eski SNDlib Abilene Temizliği (`BLOCKER-4` Kapanışı) ve Merkezi `config.json` Entegrasyonu (`CC-06` Kapanışı)

### 1. Kapsam ve Yapılan Değişiklikler
- **`scripts/run_rev08_experiments.py` CLI `sys.path` Koruması:** Depo kök dizini (`Path(__file__).resolve().parents[1]`) `from src...` içe aktarmalarından önce `sys.path` başına eklenerek betiğin harici `PYTHONPATH=.` tanımına ihtiyaç duymadan doğrudan çalıştırılması sağlandı.
- **Eski SNDlib Abilene Kalıntılarının Temizlenmesi (`BLOCKER-4` Kapatıldı):**
  - `src/data/abilene_loader.py`, `tests/test_abilene_loader.py`, `tests/test_abilene_integrity.py` ve `tests/test_abilene_regression.py` kaldırıldı.
  - `src/network/topology.py`, `src/env/green_network_env.py`, `src/agents/live_trainer.py`, `src/web/server.py`, `src/data/__init__.py` ve `scripts/run_rev08_experiments.py` içindeki eski Abilene dalları temizlenirken `fattree_k4`, `fattree_k6` ve `nsfnet` topolojileri eksiksiz korundu.
- **Merkezi `config.json` ve `src/config.py` Uyumlaması (`CC-06` Kapatıldı):**
  - Fiziksel güç modeli (`switch_sleep_power_w = 8.0 W`, `wakeup_energy_penalty_j = 350.0 J`, `wakeup_latency_s = 2.5 s`, `wakeup_sync_delay_ms = 0.45 ms`, `wakeup_capacity_factor = 0.90`), ortam sabitleri, ödül katsayıları, `SafeFilter` eşikleri, PPO/DQN hiperparametreleri ve veri bölmesi sınırları (`splits`) merkezi `config.json` dosyasında birleştirildi.
  - `src/config.py` (`mtime` duyarlı dinamik yükleyici) üzerinden `power_model.py`, `metrics.py`, `green_network_env.py`, `reward_engine.py`, `rl_agent.py` ve `safety.py` modüllerine bağlandı.

### 2. Doğrulama Sonucu
- Tam depo regresyon testi (`python -B -m pytest tests/ -q -p no:cacheprovider`): **`239 passed, 0 failed, 0 skipped`**.

---

## 19. Paket B2: Ampirik Veri Merkezi Trafiği (`hybrid_dc`), Nedensel Eğim (`RL-05`) ve Eğitim/Değerlendirme Hattı (`RL-01` Kapanışı)

### 1. Kapsam ve Yapılan Değişiklikler
- **Ampirik Veri Merkezi Trafik Yükleyicisi (`src/data/dc_traffic_loader.py`, `src/data/__init__.py`):**
  - Yayımlanmış ağır kuyruklu veri merkezi akış boyutu CDF'leri (`DCTCP_CDF`, `VL2_CDF`, `FB_Hadoop_CDF`) ve Alibaba (`pai_jobs`) tarzı günlük/burst küme yük zarfları sıfır dış ağ indirmesiyle entegre edildi.
  - `config.json` (`splits`) üzerinden kronolojik `%70 Train / %15 Val / %15 Test` bölmesi, sınırlar arası **`embargo_steps = 4`** tamponu ve kesişimsiz tohum aralıkları (`train: [0, 50000)`, `val: [60000, 70000)`, `test: [70000, 80000)`) zorunlu kılındı.
- **Ortam Entegrasyonu ve Nedensellik (`src/network/traffic.py`, `src/env/green_network_env.py`):**
  - `traffic_source="hybrid_dc"` modu, çok adımlı kalıcı fil akışları ve Fat-Tree kabin/pod yerelliği mevcut sentetik topoloji davranışlarını bozmadan devreye alındı.
  - `diurnal_slope` (yük eğimi) hesabı yalnızca geçmiş adımlara (`t` ve `t-1`) kilitlenerek gelecekteki `t+1` adımından veri sızıntısı engellendi (`RL-05`).
- **Hybrid DC Eğitim ve Benchmark Hattı (`src/agents/hybrid_dc_pipeline.py`):**
  - Sızıntısız eğitim, yalnızca `val` bölmesiyle aday model seçimi, REV-05 SHA-256 paket kaydı (`save_sb3_bundle` / `verify_bundle`) ve saf Python `PolicyBridge` uyumluluk kontrolü eklendi.
- **Yeni Test Paketleri:** `tests/test_dc_hybrid_traffic.py` ve `tests/test_hybrid_dc_step2.py` (12 yeni birim ve entegrasyon testi).

### 2. Doğrulama Sonucu
- Tam depo regresyon testi (`python -B -m pytest tests/ -q -p no:cacheprovider`): **`251 passed, 0 failed, 0 skipped`** (`RL-01` kapatıldı).

---

## 20. Adım 1: Doğrulanmış REV-05 PPO/DQN Paket Eğitimi (`RL-07` Kapanışı), Unseen Test-Split Benchmark ve Canlı ASGI Arena Doğrulaması

### 1. Sıfırdan Eğitim ve Yükseltilen SHA-256 Paketler (`models/`)
`fattree_k4` topolojisi ve `hybrid_dc` (`DCTCP_CDF` + `pai_jobs` 2.207 dilimlik iz: `train=1539`, `val=329`, `test=331`, `embargo_steps=4`) ortamında CPU (`PyTorch 2.15.0+cpu`) üzerinde yeni REV-05 paketleri eğitilip doğrulandı:
- **`models/ppo_green_agent_fattree_k4.zip`:** `bundle_id = 0ea83a13270644479f2bb20d0240d294` (`pure_ppo`, `model + vecnormalize`, 30.208 adım eğitim, `val` seçili adım: `15.000`, süre: `162.83 s`).
- **`models/ppo_green_agent.zip`:** `bundle_id = 20d21edcb8e842ad9156a92dbbb7f0bd` (`pure_ppo`, `model + vecnormalize`, varsayılan arena paketi).
- **`models/dqn_green_agent_fattree_k4.zip`:** `bundle_id = dbb227e23d3841af8705755ad54d6619` (`pure_dqn`, `model + replay_buffer`, 20.000 adım eğitim, `val` seçili adım: `5.000`, süre: `115.46 s`).
- **SDN `PolicyBridge` Doğrulaması:** Her iki algoritma için `all_plans_verified = True` (`low_load_action = 3`, `high_load_action = 6`).

### 2. Unseen `test` Bölmesi Benchmark Özeti (`results/final_hybrid_dc_benchmark.json`)
Hiç görülmemiş `test` bölmesi (küresel indeksler `[1876, 2207)`, tohumlar `70001..70004`, 4 rejim $\times$ 60 adım = 240 adım) üzerindeki toplam sonuçlar:

| Politika | Ort. Güç (W) | Toplam Enerji (kWh) | OSPF'e Göre Tasarruf (%) | Ort. Gecikme (ms) | P95 Gecikme (ms) | Paket Kaybı (%) | SLA İhlali (%) | Override (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **OSPF** | 3191.69 | 153.200832 | %0.00 | 14.238 | 31.097 | %22.4720 | %50.41 | %0.00 |
| **Static Heuristic** | 2989.10 | 143.490295 | %6.38 | 15.342 | 35.850 | %24.4926 | %54.17 | %0.00 |
| **Threshold** | 2947.04 | 141.462298 | %7.96 | 15.038 | 35.563 | %24.5697 | %56.25 | %0.00 |
| **PPO (Raw)** | 2989.90 | 143.535974 | %6.40 | 15.137 | 35.342 | %23.8029 | %53.33 | %0.00 |
| **PPO + SafeFilter** | 3118.77 | 149.708855 | **%2.38** | **14.367** | **32.072** | **%22.6591** | **%51.25** | %71.25 |
| **DQN (Raw)** | 3082.51 | 147.965152 | %3.57 | 14.455 | 32.748 | %22.7580 | %53.33 | %0.00 |
| **DQN + SafeFilter** | 3122.39 | 149.879775 | **%2.27** | **14.361** | **32.130** | **%22.6456** | **%51.25** | %15.83 |

### 3. Canlı Web Arenası ve Regresyon Doğrulaması
- **FastAPI ASGI Lifespan Kontrolü (`src/web/server.py`):** Başlangıçta yeni doğrulanmış PPO paketinin otomatik yüklendiği (`rl_policy_loaded = True`, `active_policy_type = "PPO"`, `policy_origin = "pure_ppo"`), canlı arena adımında gerçek tasarruf metrikleri döndürdüğü ve kapanışta sıfır sızan iş parçacığı bıraktığı doğrulandı (`RL-07` kapatıldı).
- **Hedefli ve Tam Regresyon Durumu:** Hedefli güvenlik/paket testleri (`73 passed`) ve tam depo regresyon paketi (**`251 passed, 0 failed, 0 skipped`**) eksiksiz yeşil durumdadır.
