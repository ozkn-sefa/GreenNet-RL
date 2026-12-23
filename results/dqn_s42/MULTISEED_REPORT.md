# GreenNet-RL Final — Çoklu-Seed PPO vs DQN Karşılaştırma Raporu

- **Algoritmalar:** `['DQN']` | **Seeds:** `[42]` | **Adım:** `48000`
- **Ödül Profili:** `lowlat` (`use_safety_filter=False`, `reward_mode=physics_util`) | **Burst Olasılığı:** `0.0`

## Senaryo: `diurnal_27g`
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme (ms) | Kayıp (%) | SLA (%) | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| **OSPF (9/9)** | %0.00 | 1.116 | %0.0000 | %0.00 | 0.000 | 0 |
| **Calib-Thresh (27G)** | %7.76 | 1.279 | %0.0000 | %0.00 | 0.960 | 12 |
| **Util-Hysteresis** | %7.96 | 1.364 | %0.0000 | %0.00 | 0.855 | 17 |
| **DQN (1 seed)** | %8.31 ± 0.00 | 1.373 ± 0.000 | %0.0000 ± 0.0000 | %0.00 ± 0.00 | 0.957 ± 0.000 | 21.0 ± 0.0 |

## Senaryo: `alibaba_27g`
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme (ms) | Kayıp (%) | SLA (%) | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| **OSPF (9/9)** | %0.00 | 0.997 | %0.0000 | %0.00 | 0.000 | 0 |
| **Calib-Thresh (27G)** | %7.88 | 1.366 | %0.0581 | %2.47 | 0.591 | 165 |
| **Util-Hysteresis** | %8.11 | 1.384 | %0.0680 | %2.47 | 0.556 | 50 |
| **DQN (1 seed)** | %9.11 ± 0.00 | 1.523 ± 0.000 | %0.0840 ± 0.0000 | %3.70 ± 0.00 | 0.556 ± 0.000 | 126.0 ± 0.0 |

## Senaryo: `perm_diurnal`
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme (ms) | Kayıp (%) | SLA (%) | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| **OSPF (9/9)** | %0.00 | 3.102 | %2.8290 | %32.50 | 0.000 | 0 |
| **Calib-Thresh (27G)** | %7.78 | 4.025 | %5.5877 | %40.00 | 0.960 | 12 |
| **Util-Hysteresis** | %4.08 | 3.159 | %2.8290 | %32.50 | 0.808 | 19 |
| **DQN (1 seed)** | %6.40 ± 0.00 | 3.602 ± 0.000 | %3.7410 ± 0.0000 | %37.50 ± 0.00 | 0.967 ± 0.000 | 16.0 ± 0.0 |

## Senaryo: `hotspot_alibaba`
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme (ms) | Kayıp (%) | SLA (%) | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| **OSPF (9/9)** | %0.00 | 1.504 | %0.0000 | %0.00 | 0.000 | 0 |
| **Calib-Thresh (27G)** | %8.03 | 2.713 | %1.1102 | %25.93 | 0.585 | 157 |
| **Util-Hysteresis** | %0.43 | 1.517 | %0.0000 | %0.00 | 0.246 | 8 |
| **DQN (1 seed)** | %8.24 ± 0.00 | 2.819 ± 0.000 | %0.9570 ± 0.0000 | %25.31 ± 0.00 | 0.548 ± 0.000 | 112.0 ± 0.0 |
