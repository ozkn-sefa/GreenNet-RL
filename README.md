# GreenNet-RL Final — Temiz Teslim ve Doğrulama Paketi

**Fat-Tree k=6 (`1 Gbps` Full-Duplex, `54 Gbps` exact bisection, `equal_split` ECMP)** üzerinde **sıfır lookup tablosu ve sıfır kalkan** ile eğitilmiş saf Pekiştirmeli Öğrenme (PPO) enerji optimizasyon sistemi.

## Hızlı Başlatma (Windows)
1. **Canlı Web Paneli:** `baslat.bat` dosyasına çift tıklayın → `http://127.0.0.1:8000`
   * Varsayılan şampiyon model: **`PPO Cont-27G-LowLat`** (`r = 0.964`, `%8.50` net / `%14.45` max şasi, `max 2.10 ms`, `%0.0000` kayıp)
   * Canlı sunum için: **`🌊 Dalgalı (5 sn)`** butonu
2. **Gerçek Veri Doğrulama Testi:** `dogrula_gercek_veri.bat` dosyasına çift tıklayın
   * Çıktılar: `results/final_verification/` altında JSON, grafik ve rapor üretir.
3. **Birim Testleri:**
   ```powershell
   ..\venv\Scripts\python.exe -m pytest tests -q
   ```

## Klasör Yapısı
* `src/` — Temiz simülatör (`routing_engine.py` full-duplex + equal-split ECMP, `reward_engine.py`, `power_model.py`, `web/`)
* `models/cont27g_lowlat/` — Şampiyon model (**`PPO Cont-27G-LowLat`**)
* `models/continuous_k6_27g/` — Maks. enerji tasarrufu modeli (**`PPO Cont-27G`**)
* `data/alibaba/pai_job_no_estimate_100K.csv` — 100.000 gerçek Alibaba PAI 2020 işi (kronolojik %70/embargo/%15/embargo/%15)
* `scripts/verify_real_trace_final.py` — Tek komutla yeniden üretilebilir gerçek iz doğrulaması
* `scripts/train_multiseed_compare.py` — Aynı `Cont-27G-LowLat` ödülüyle çoklu-seed **PPO vs DQN** eğitimi (`--burst-prob` destekli) + 4 senaryolu otomatik değerlendirme (`diurnal_27g`, `alibaba_27g`, `perm_diurnal`, `hotspot_alibaba`)
* `mininet/` — Linux VM üzerinde `1:6.75` ölçekli (`148.15 Mbps` link / `4.0 Gbps` trafik) gerçek **Mininet + Open vSwitch + OpenFlow 1.3** doğrulama paketi (`USE_TC=1`, `PROFILE=alibaba`, `COOLDOWN=6.0` destekli)
* `PROJE_RAPORU.md` — Tüm deneysel sonuçları ve Mininet 18-faz tablosunu içeren detaylı proje raporu
* `results/final_verification/` — Doğrulama sonuçları (`verification_results.json`, `real_trace_verification.png`, `VERIFICATION_REPORT.md`)

## Akademik Notlar
* Tüm güç/enerji/CO₂ değerleri (`140W` şasi, `8W` uyku, `3W` aktif port, `0.5W` LPI, `350J` uyanma) üretici datasheet aralıklarına dayalı analitik **`[SIMULATED_ENERGY]`** modelidir; donanım wattmetresiyle ölçülmemiştir.
* Alibaba PAI 2020 doğrudan ağ paketi değil GPU iş yoğunluğu zaman serisidir; gerçek dalgalanma eğrisi sızıntısız (`train p98`) şekilde `1.5 → 27.0 Gbps` aralığına ölçeklenmiştir.

