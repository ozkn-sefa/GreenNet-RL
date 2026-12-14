# GreenNet-RL — Modüler Sistem, SDN ve Güvenlik Mimarisi (`ARCHITECTURE.md`)

## 1. Mimari Genel Bakış

**GreenNet-RL**, veri merkezi ağlarında (Fat-Tree $k=4, k=6$) ve geniş alan omurga ağlarında (NSFNET) enerji tüketimini Hizmet Kalitesi (QoS: uçtan uca gecikme, paket kaybı, SLA ihlali) kısıtları altında minimize etmek üzere tasarlanmış modüler bir **Pekiştirmeli Öğrenme (RL) Dijital İkizi ve SDN Kontrol Düzlemi** mimarisidir.

Sistem; merkezi konfigürasyon yönetimi (`config.json`), sızıntısız ampirik veri merkezi trafiği (`hybrid_dc`), durumsuz (stateless) yönlendirme ve ödül motorları (`CC-01`), nedensel güvenlik filtrelemesi (`RL-05`), kriptografik SHA-256 doğrulamalı model paketleri (`REV-05`) ve kilit sıralamalı tek süreçli FastAPI telemetri sunucusundan (`SEC-02`) oluşur.

---

## 2. Katmanlı Modüler Mimari Diyagramı

```mermaid
flowchart TD
    subgraph ConfigLayer ["1. Merkezi Yapılandırma Katmanı"]
        CFG["config.json (Güç, Ortam, Ödül, Güvenlik, RL, Splits)"]
        CFGP["src/config.py (mtime-duyarlı load_config / get_config_section)"]
        CFG --> CFGP
    end

    subgraph DataAndNetwork ["2. Veri ve Ağ Fizik Katmanı"]
        DCL["src/data/dc_traffic_loader.py (DCTCP/VL2/FB_Hadoop CDF + Alibaba İz + Embargo Split)"]
        TRF["src/network/traffic.py (TrafficGenerator & LocalityConfig)"]
        TOP["src/network/topology.py (FatTree k=4/k=6, NSFNET, TopologyFactory)"]
        PWR["src/network/power_model.py (140W Aktif / 8W Uyku, 350J Uyanma, IEEE 802.3az EEE/LPI)"]
        DCL --> TRF
    end

    subgraph EnvLayer ["3. Gymnasium MDP ve Nedensel Güvenlik Katmanı"]
        ENV["src/env/green_network_env.py (GreenNetworkEnv + Nedensel SafeFilter)"]
        RTE["src/env/routing_engine.py (FlowRoutingEngine - Durumsuz ECMP & Kuyruk Gecikmesi)"]
        RWD["src/env/reward_engine.py (GreenRewardEngine - Çok Amaçlı Ödül & C9 Omurga İsrafı)"]
        MET["src/metrics.py (Birleşik Enerji, Karbon ve Ağırlıklı QoS Metrikleri)"]
        ENV --> RTE
        ENV --> RWD
        RTE --> MET
        RWD --> MET
    end

    subgraph AgentAndBundle ["4. RL Ajan, Doğrulanmış Paket ve Eğitim Hattı"]
        BND["src/agents/checkpoint_bundle.py (save_sb3_bundle / verify_bundle / promote_bundle)"]
        RLA["src/agents/rl_agent.py (GreenRLAgent PPO/DQN + GreenDCNFeaturesExtractor)"]
        PIP["src/agents/hybrid_dc_pipeline.py (Sızıntısız Train -> Val Seçimi -> Unseen Test)"]
        SAF["src/agents/safety.py (SafeAgent & Standart Override Telemetrisi)"]
        PIP --> BND
        BND --> RLA
        RLA --> SAF
    end

    subgraph SDNAndWeb ["5. SDN Denetleyici ve SEC-02 Web Telemetri Katmanı"]
        BRG["src/sdn/policy_bridge.py (Saf Python OpenFlow Plan Üretici & Doğrulayıcı)"]
        SDN["src/sdn/controller.py & mininet_exporter.py (Ryu OpenFlow 1.3 & Mininet)"]
        SRV["src/web/server.py & live_trainer.py (FastAPI Lifespan, Kilit Hiyerarşisi, Arena)"]
        BND --> BRG
        BRG --> SDN
        BND --> SRV
    end

    CFGP --> DataAndNetwork
    CFGP --> EnvLayer
    CFGP --> AgentAndBundle
    DataAndNetwork --> ENV
    ENV --> AgentAndBundle
    ENV --> SRV
```

---

## 3. Çekirdek Alt Sistemler ve Sorumlulukları

### 3.1. Merkezi Yapılandırma (`config.json` & `src/config.py`)
- **`load_config()` ve `get_config_section()` (`CC-06`):** Kök dizindeki `config.json` dosyasını dosya değişiklik zamanına (`st_mtime_ns`) duyarlı önbellekle okur ve derin kopya (`deepcopy`) döndürür.
- Sabit kodlanmış (hardcoded) parametreleri ortadan kaldırarak `power_model`, `environment`, `reward` (`weights` ve `coefficients`), `safety`, `agents` (`ppo`, `dqn`) ve `splits` bölümlerini çalışma zamanında tüm modüllere tek merkezden besler.

### 3.2. Ampirik Veri Merkezi Trafiği ve Sızıntısız Bölme (`src/data/dc_traffic_loader.py`)
- **Ampirik Akış Boyutu Dağılımları (`EmpiricalFlowCDF`):** Yayımlanmış `DCTCP_CDF` (Web Search), `VL2_CDF` (Data Mining) ve `FB_Hadoop_CDF` ağır kuyruklu dağılımlarını sıfır dış ağ indirmesiyle yerleşik olarak sunar; yerel CDF dosyaları mevcutsa otomatik doğrular ve yükler.
- **Küme Zaman Serisi (`ClusterTemporalTrace`):** Alibaba `pai_jobs` tarzı günlük/ani yük değişim zarflarını ve yerel CSV/`tar.gz` izlerini bellek-dostu akış (streaming) modunda okur.
- **Kronolojik Embargo ve Tohum İzolasyonu (`split_temporal_trace`):** Zaman serisini `train` (`%70`), `val` (`%15`) ve `test` (`%15`) pencerelerine ayırırken pencereler arasına `embargo_steps = 4` adım tampon koyar. Tohum havuzları kesişimsizdir: `train: [0, 50.000)`, `val: [60.000, 70.000)`, `test: [70.000, 80.000)`.

### 3.3. Ağ Topolojileri, Trafik Üretimi ve Fiziksel Güç Modeli (`src/network/`)
- **`topology.py` (`TopologyFactory` & `TOPOLOGY_SPECS`):**
  - `FatTreeTopology` ($k=4$: 20 switch, 16 host, 48 bağlantı; $k=6$: 45 switch, 54 host, 162 bağlantı) ve `NSFNETTopology` (14 switch, 14 host, 35 bağlantı) sınıflarını yönetir.
  - Desteklenmeyen topoloji isimlerinde sessiz geri dönüş (silent fallback) yapmaz; anında `ValueError` fırlatır (`CC-03`/`CC-04`).
- **`traffic.py` (`TrafficGenerator`):**
  - Hem sentetik (`diurnal`, `dc_pareto`) hem de `traffic_source="hybrid_dc"` iş yüklerini üretir.
  - Çok adımlı kalıcı fil akışlarını (persistent elephant flows) ve Fat-Tree kabin/pod yerelliğini (`LocalityConfig`) korur.
- **`power_model.py` (`PowerModel` & `SwitchPowerProfile`):**
  - Aktif şasi taban gücü (`140.0 W`), hızlı uyanabilen bekleme modu (`switch_sleep_power_w = 8.0 W`), uyanma enerji cezası (`350.0 J`, `2.5 s` gecikme, `wakeup_sync_delay_ms = 0.45 ms`, `wakeup_capacity_factor = 0.90`) ve IEEE 802.3az EEE/LPI port güç ölçeklemesini (`1.0 W` LPI $\leftrightarrow$ `12.0 W` aktif, `2.0 J` port uyanma) analitik olarak hesaplar.

### 3.4. Modüler MDP Ortamı, Yönlendirme ve Ödül Motorları (`src/env/`)
`REV-07` (`CC-01`) kapsamında monolitik simülasyon mantığı tek sorumluluk ilkesine göre üç bileşene ayrılmıştır:
1. **`FlowRoutingEngine` (`src/env/routing_engine.py`):**
   - Aktif alt-graf üzerinde durumsuz (stateless) ECMP akış yönlendirmesi yapar.
   - Kapasite aşımı, yönlendirilemeyen (unroutable) akış kaybı, sonlu tampon kuyruk gecikmesi (`queue_delay_ms`, 15 ms üst sınırlı) ve trafik ağırlıklı P95/P99 gecikme yüzdeliklerini (`src/metrics.py`) hesaplar.
2. **`GreenRewardEngine` (`src/env/reward_engine.py`):**
   - Enerji tasarrufu ödülünü, yalnızca omurga/podlar arası kullanıma duyarlı aşırı core tahsisat cezasını (`C9` düzeltmesi), SLA gecikme/kayıp cezalarını, `min_dwell_steps` flapping cezasını ve uyanma/override maliyetlerini tip güvenli bileşen sözlüğü (`reward_components`) halinde üretir.
3. **`GreenNetworkEnv` (`src/env/green_network_env.py`):**
   - Gymnasium `Env` yaşam döngüsünü, yerel izole PRNG akışını (`self.np_random`, küresel `seed=42` sızıntısı olmadan `RL-06`) ve nedensel **`SafeFilter`** (`RL-05`) denetimini yürütür.
   - `hybrid_dc` modunda `diurnal_slope` özniteliğini yalnızca geçmiş adımlardan (`current_step` ve `current_step - 1`) türeterek gelecekteki `t+1` talebine bakılmasını kesin olarak engeller.
   - Uygulanan eylemi (`applied_action`), talep edilen ham eylemi (`requested_action`) ve güvenlik müdahalesini (`action_overridden`) standart telemetri anahtarlarıyla döndürür (`BLOCKER-3` kapalı).

### 3.5. Kriptografik Checkpoint Paketleri ve Hybrid DC Eğitim Hattı (`src/agents/`)
- **`checkpoint_bundle.py` (`REV-05`):**
  - Bir SB3 modelini tekil `.zip` yerine atomik olarak doğrulanan çok bileşenli bir paket (`<stem>.zip`, opsiyonel `<stem>_vecnormalize.pkl`, opsiyonel `<stem>_replay_buffer.pkl` ve `<stem>_metadata.json`) olarak yönetir.
  - `save_sb3_bundle()` önce tüm bileşenleri kardeş geçici dosyalara yazar, SHA-256 özetlerini ve bayt boyutlarını hesaplar, yedekli `os.replace` ile yayınlar ve **en son** metadata manifestosunu yazar; hata anında otomatik geri alma (`rollback`) uygular.
  - `verify_bundle(..., require_metadata=True)` yükleme öncesinde tüm SHA-256 özetlerini, topolojiyi, algoritmayı (`PPO`/`DQN`), `green_mode` değerini, gözlem/eylem uzaylarını ve politika kökenini (`pure_ppo`, `pure_dqn`, `experimental_bc_ppo_hybrid`) doğrular (fail-closed).
  - `promote_bundle()` yalnızca QoS/validasyon kriterlerinden geçen doğrulanmış adayları hedef dağıtım yoluna yükseltir.
- **`rl_agent.py` (`GreenRLAgent`):**
  - `auto_load=False` güvenli varsayılanıyla çalışır (`RL-02`); doğrulanmamış veya uyumsuz hiçbir modeli sessizce rastgele ağ ya da sezgisel politika ile değiştirmez.
  - Devam (`continue`) modunda DQN için eşleşen doğrulanmış `replay_buffer`, PPO için `VecNormalize` ve optimizer durumunu korur; `warm_start` modunda ise yalnızca uyumlu politika ağırlıklarını taze optimizer ve sıfırlanmış adım sayacına aktarır (`024-C`).
- **`hybrid_dc_pipeline.py`:**
  - `load_hybrid_dc_splits()`, `train_hybrid_dc_agent()`, `benchmark_hybrid_dc_test_split()` ve `verify_policy_bridge_compatibility()` fonksiyonlarıyla sızıntısız eğitim, yalnızca `val` bölmesi üzerinden model seçimi ve dokunulmamış `test` bölmesi üzerinde adil karşılaştırma hattını sağlar.

### 3.6. SDN Kontrol Katmanı (`src/sdn/`)
- **`policy_bridge.py` (`PolicyBridge`):** Harici ağ simülatörü bağımlılığı gerektirmeden doğrulanmış REV-05 PPO/DQN paketlerini yükler, canlı port/bağlantı istatistiklerini (`VecNormalize` istatistikleri dondurulmuş halde) ortam gözlem vektörüne dönüştürür ve seçilen yeşil yönlendirme eylemini doğrulanabilir OpenFlow 1.3 akış/port güç planlarına çevirir.
- **`controller.py` & `mininet_exporter.py`:** Üretilen topoloji ve politikaları Ryu SDN denetleyicisi ve Mininet topoloji betiklerine dışa aktarır.

### 3.7. FastAPI Telemetri Sunucusu, Yaşam Döngüsü ve Eşzamanlılık (`src/web/server.py` — `SEC-02`)

```mermaid
sequenceDiagram
    participant Uvicorn as "Uvicorn ASGI Süreci"
    participant Lifespan as "_lifespan(app)"
    participant Locks as "Kilit Hiyerarşisi (sim_engine._lock -> _arena_lock)"
    participant Arena as "LiveHeadToHeadArena & SimulationEngine"
    participant Bundle as "verify_bundle (REV-05)"

    Uvicorn->>Lifespan: Startup
    Lifespan->>Bundle: models/ppo_green_agent_fattree_k4.zip SHA-256 & Şema Kontrolü
    alt Doğrulanmış Paket Mevcut
        Bundle-->>Arena: rl_policy_loaded=True, active_policy_type="PPO"
    else Paket Yok / Uyumsuz
        Bundle-->>Arena: rl_policy_loaded=False, active_policy_type="UNLOADED" (JSON null metrikler)
    end
    Uvicorn->>Locks: Eşzamanlı HTTP / WebSocket İsteği
    Locks->>Arena: Kilit Sırası: 1. sim_engine._lock -> 2. _arena_lock (Atomik Geri-Alma Korumalı)
    Uvicorn->>Lifespan: Shutdown
    Lifespan->>Arena: shutdown_server_state() (Arka plan eğitim iş parçacıklarını temiz kapat)
```

- **İçe Aktarma Yan Etkisizliği:** Modül import edildiğinde arka plan iş parçacığı veya ağır simülatör başlatılmaz; tüm durum `FastAPI(lifespan=_lifespan)` kancası içinde (`initialize_server_state` / `shutdown_server_state`) yönetilir.
- **Kilit Sıralaması (Deadlock Önleme):** Paylaşılan durum mutasyonlarında kilitler daima **`1. sim_engine._lock` $\rightarrow$ `2. _arena_lock`** sırasıyla alınır; arka plan eğitimi süresince kilit tutulmaz.
- **Kısmi Durum Geri-Alma (Rollback) ve Dürüst Telemetri (`RL-04`):** Topoloji değişimi veya `/api/train/apply` sırasında doğrulama hatası oluşursa önceki geçerli ortam ve ajan durumu atomik olarak geri yüklenir. Geçerli RL modeli yüklü olmadığında karşılaştırma tasarruf metrikleri uydurulmaz, JSON `null` ve `active_policy_type = "UNLOADED"` olarak döner.
- **Güvenilir Yol Kısıtlaması (`SEC-01`):** Yalnızca izin verilen `models/` dizini altındaki doğrulanmış paket yolları kabul edilir; dizin aşımı (path traversal) engellenir.

---

## 4. Kalite Güvencesi ve Doğrulama Kapsamı

Tüm mimari sözleşmeler `tests/` altındaki **251 otomatik test** (`python -B -m pytest tests/ -q -p no:cacheprovider` $\rightarrow$ `251 passed, 0 failed, 0 skipped`) ile doğrulanmaktadır:
- **REV-05 Paket ve RL Doğruluğu:** `test_checkpoint_bundle.py`, `test_rl_correctness.py`, `test_telemetry_normalization.py`, `test_training_lifecycle.py`
- **REV-06 Nedensel Güvenlik ve SLA:** `test_rev06_safety_sla.py`, `test_env.py`, `test_audit_fixes.py`
- **REV-07 Modüler Temiz Kod ve `config.json`:** `test_rev07_modular_clean_code.py`, `test_routing.py`, `test_qos.py`, `test_energy.py`, `test_action_mapping.py`
- **REV-08 & Hybrid DC Sızıntısız Deney Hattı:** `test_dc_hybrid_traffic.py`, `test_hybrid_dc_step2.py`, `test_rev08_reproducible_experiments.py`
- **SEC-01 / SEC-02 / SDN Entegrasyonu:** `test_web_security.py`, `test_sec02_concurrency.py`, `test_sdn_bridge.py`, `test_mininet_script.py`
