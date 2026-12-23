# GreenNet-RL Final — Çoklu-Seed PPO vs DQN Karşılaştırma Raporu

- **Algoritmalar:** `['RPPO']` | **Seeds:** `[42]` | **Adım:** `48000`
- **Ödül Profili:** `lowlat` (`use_safety_filter=False`, `reward_mode=physics_util`) | **Burst Olasılığı:** `0.0`

## Senaryo: `diurnal_27g`
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme (ms) | Kayıp (%) | SLA (%) | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| **OSPF (9/9)** | %0.00 | 1.116 | %0.0000 | %0.00 | 0.000 | 0 |
| **ElasticTree-Greedy (NSDI'10)** | %9.44 | 1.505 | %0.0000 | %0.00 | 0.874 | 17 |
| **Calib-Thresh (27G)** | %7.76 | 1.279 | %0.0000 | %0.00 | 0.960 | 12 |
| **Util-Hysteresis** | %7.96 | 1.364 | %0.0000 | %0.00 | 0.855 | 17 |
| **RPPO (1 seed)** | %5.09 ± 0.00 | 1.194 ± 0.000 | %0.0000 ± 0.0000 | %0.00 ± 0.00 | 0.751 ± 0.000 | 18.0 ± 0.0 |

## Senaryo: `alibaba_27g`
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme (ms) | Kayıp (%) | SLA (%) | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| **OSPF (9/9)** | %0.00 | 0.997 | %0.0000 | %0.00 | 0.000 | 0 |
| **ElasticTree-Greedy (NSDI'10)** | %9.44 | 1.712 | %0.2699 | %7.41 | 0.518 | 112 |
| **Calib-Thresh (27G)** | %7.88 | 1.366 | %0.0581 | %2.47 | 0.591 | 165 |
| **Util-Hysteresis** | %8.11 | 1.384 | %0.0680 | %2.47 | 0.556 | 50 |
| **RPPO (1 seed)** | %2.58 ± 0.00 | 1.038 ± 0.000 | %0.0000 ± 0.0000 | %0.00 ± 0.00 | 0.335 ± 0.000 | 16.0 ± 0.0 |

## Senaryo: `perm_diurnal`
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme (ms) | Kayıp (%) | SLA (%) | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| **OSPF (9/9)** | %0.00 | 3.102 | %2.8290 | %32.50 | 0.000 | 0 |
| **ElasticTree-Greedy (NSDI'10)** | %5.61 | 3.300 | %2.9159 | %35.00 | 0.862 | 45 |
| **Calib-Thresh (27G)** | %7.78 | 4.025 | %5.5877 | %40.00 | 0.960 | 12 |
| **Util-Hysteresis** | %4.08 | 3.159 | %2.8290 | %32.50 | 0.808 | 19 |
| **RPPO (1 seed)** | %4.53 ± 0.00 | 3.431 ± 0.000 | %3.9320 ± 0.0000 | %35.83 ± 0.00 | 0.690 ± 0.000 | 18.0 ± 0.0 |

## Senaryo: `hotspot_alibaba`
| Politika | Tasarruf (`vs OSPF+EEE`) | Ort. Gecikme (ms) | Kayıp (%) | SLA (%) | `r` | Core Δ |
|---|---:|---:|---:|---:|---:|---:|
| **OSPF (9/9)** | %0.00 | 1.504 | %0.0000 | %0.00 | 0.000 | 0 |
| **ElasticTree-Greedy (NSDI'10)** | %4.79 | 2.225 | %0.7770 | %15.43 | 0.459 | 152 |
| **Calib-Thresh (27G)** | %8.03 | 2.713 | %1.1102 | %25.93 | 0.585 | 157 |
| **Util-Hysteresis** | %0.43 | 1.517 | %0.0000 | %0.00 | 0.246 | 8 |
| **RPPO (1 seed)** | %2.46 ± 0.00 | 1.595 ± 0.000 | %0.0000 ± 0.0000 | %0.00 ± 0.00 | 0.311 ± 0.000 | 8.0 ± 0.0 |
