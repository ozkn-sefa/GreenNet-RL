# GreenNet-RL Final — Çoklu-Seed PPO vs DQN Karşılaştırma Raporu

- **Algoritmalar:** `['PPO']` | **Seeds:** `[42]` | **Adım:** `48000`
- **Ödül Profili:** `lowlat` (`use_safety_filter=False`, `reward_mode=physics_util`) | **Burst Olasılığı:** `0.12`

## Senaryo: `diurnal_27g`
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme (ms) | Kayıp (%) | SLA (%) | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| **OSPF (9/9)** | %0.00 | 1.116 | %0.0000 | %0.00 | 0.000 | 0 |
| **Calib-Thresh (27G)** | %7.76 | 1.279 | %0.0000 | %0.00 | 0.960 | 12 |
| **Util-Hysteresis** | %7.96 | 1.364 | %0.0000 | %0.00 | 0.855 | 17 |
| **PPO (1 seed)** | %5.75 ± 0.00 | 1.216 ± 0.000 | %0.0000 ± 0.0000 | %0.00 ± 0.00 | 0.886 ± 0.000 | 10.0 ± 0.0 |

## Senaryo: `alibaba_27g`
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme (ms) | Kayıp (%) | SLA (%) | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| **OSPF (9/9)** | %0.00 | 0.997 | %0.0000 | %0.00 | 0.000 | 0 |
| **Calib-Thresh (27G)** | %7.88 | 1.366 | %0.0581 | %2.47 | 0.591 | 165 |
| **Util-Hysteresis** | %8.11 | 1.384 | %0.0680 | %2.47 | 0.556 | 50 |
| **PPO (1 seed)** | %5.75 ± 0.00 | 1.162 ± 0.000 | %0.0000 ± 0.0000 | %0.62 ± 0.00 | 0.586 ± 0.000 | 84.0 ± 0.0 |

## Senaryo: `perm_diurnal`
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme (ms) | Kayıp (%) | SLA (%) | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| **OSPF (9/9)** | %0.00 | 3.102 | %2.8290 | %32.50 | 0.000 | 0 |
| **Calib-Thresh (27G)** | %7.78 | 4.025 | %5.5877 | %40.00 | 0.960 | 12 |
| **Util-Hysteresis** | %4.08 | 3.159 | %2.8290 | %32.50 | 0.808 | 19 |
| **PPO (1 seed)** | %5.32 ± 0.00 | 3.465 ± 0.000 | %3.9320 ± 0.0000 | %35.83 ± 0.00 | 0.869 ± 0.000 | 10.0 ± 0.0 |

## Senaryo: `hotspot_alibaba`
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme (ms) | Kayıp (%) | SLA (%) | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| **OSPF (9/9)** | %0.00 | 1.504 | %0.0000 | %0.00 | 0.000 | 0 |
| **Calib-Thresh (27G)** | %8.03 | 2.713 | %1.1102 | %25.93 | 0.585 | 157 |
| **Util-Hysteresis** | %0.43 | 1.517 | %0.0000 | %0.00 | 0.246 | 8 |
| **PPO (1 seed)** | %4.73 ± 0.00 | 1.877 ± 0.000 | %0.1680 ± 0.0000 | %5.56 ± 0.00 | 0.546 ± 0.000 | 76.0 ± 0.0 |
