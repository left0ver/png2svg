# PNG2SVG v4 Verification Report — `v53_offline` (`--mode offline`)

## Headline Summary (Official `selftest.py --native`)
- **Tasks Scored**: 10/10 | **Strict Valid**: 10/10 (0 violations required)
- **Audit Status**: PASS

| Metric | v3 Baseline | Current Run | Delta (v4 - v3) |
|---|---:|---:|---:|
| **Total Score** | 61.34 | **80.64** | **+19.30** |
| Primitive F1 (40%) | 66.98% | 78.82% | +11.84 |
| Semantic Macro F1 (30%) | 21.33% | 64.95% | +43.62 |
| Rendered Geo F1 (20%) | 99.35% | 99.85% | +0.50 |
| Text F1 (10%) | 82.79% | 96.58% | +13.79 |
| Mean Latency (s/img) | 9.30s | 19.87s | +10.57s |
| Mean Cost ($/img) | $0.00000 | $0.00000 | — |
| Total FP-Only Classes | 1 | 0 | -1 |

## Per-Task Breakdown
| Task | Type | Total (Δ) | Prim (Δ) | Sem (Δ) | Rend (Δ) | Text (Δ) | Strict | FP Classes | Time | Cost |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `001` | architectural | **89.49** (+20.29) | 87.73 (+14.56) | 81.70 (+41.92) | 99.96 (+0.64) | 98.89 (+17.57) | 1 | none | 14.7s | $0 |
| `002` | architectural | **76.28** (+17.39) | 70.37 (+9.93) | 61.62 (+34.07) | 99.79 (+0.79) | 96.87 (+30.39) | 1 | none | 16.0s | $0 |
| `003` | architectural | **87.66** (+14.94) | 86.66 (+10.26) | 78.49 (+33.08) | 99.93 (+0.14) | 94.62 (+8.91) | 1 | none | 16.8s | $0 |
| `004` | architectural | **67.30** (+14.18) | 62.97 (+10.96) | 41.39 (+24.93) | 99.83 (+0.84) | 97.28 (+21.46) | 1 | none | 19.1s | $0 |
| `005` | architectural | **63.10** (+12.18) | 58.93 (+10.41) | 33.20 (+20.78) | 99.79 (+1.36) | 96.12 (+15.09) | 1 | none | 25.2s | $0 |
| `006` | structural_hybrid | **87.74** (+18.38) | 90.05 (+5.74) | 72.50 (+51.52) | 99.99 (+0.07) | 99.70 (+6.10) | 1 | none | 14.8s | $0 |
| `007` | structural_foundation | **93.17** (+34.63) | 93.79 (+20.35) | 85.66 (+85.34) | 99.97 (+0.36) | 99.66 (+8.22) | 1 | none | 20.2s | $0 |
| `008` | structural_beam_rebar | **94.53** (+20.40) | 93.37 (+8.49) | 91.76 (+55.30) | 99.74 (+0.10) | 97.09 (+3.92) | 1 | none | 18.5s | $0 |
| `009` | structural_steel | **76.20** (+19.40) | 76.28 (+11.27) | 54.36 (+47.19) | 99.76 (+0.04) | 94.25 (+7.20) | 1 | none | 14.7s | $0 |
| `010` | structural_steel | **70.95** (+21.22) | 68.06 (+16.43) | 48.82 (+42.05) | 99.77 (+0.71) | 91.29 (+18.97) | 1 | none | 38.6s | $0 |

## Comparison vs v3+Pi DeepSeek A/B (`001`, `004`, `008`)
| Task | v3 Offline | v3+Pi DeepSeek | Current v4 | Δ vs v3+Pi |
|---|---:|---:|---:|---:|
| `001` | 69.20 | 74.08 | **89.49** | **+15.41** |
| `004` | 53.12 | 55.49 | **67.30** | **+11.81** |
| `008` | 74.13 | 74.13 | **94.53** | **+20.40** |

## Primitive Breakdown by Type (LINE / ARC / CIRCLE)
| Task | LINE F1 (P/R) | ARC F1 (P/R) | CIRCLE F1 (P/R) | Stage Timings |
|---|---|---|---|---|
| `001` | 86.9% (91/84) | 89.9% (86/94) | 98.5% (97/100) | `{'ocr_sec': 5.26, 'vec_sec': 2.32, 'sem_sec': 3.87, 'compile_verify_sec': 0.81, 'total_sec': 12.34}` |
| `002` | 68.9% (62/78) | 85.0% (87/83) | 90.5% (100/83) | `{'ocr_sec': 6.43, 'vec_sec': 3.06, 'sem_sec': 4.39, 'compile_verify_sec': 1.14, 'total_sec': 15.13}` |
| `003` | 86.2% (82/91) | 80.3% (72/91) | 97.1% (100/94) | `{'ocr_sec': 6.3, 'vec_sec': 2.6, 'sem_sec': 5.82, 'compile_verify_sec': 1.2, 'total_sec': 16.02}` |
| `004` | 69.0% (81/60) | 32.7% (77/21) | 73.7% (79/69) | `{'ocr_sec': 7.55, 'vec_sec': 3.38, 'sem_sec': 6.08, 'compile_verify_sec': 1.19, 'total_sec': 18.33}` |
| `005` | 73.5% (82/67) | 14.5% (63/8) | 50.3% (91/35) | `{'ocr_sec': 10.65, 'vec_sec': 4.63, 'sem_sec': 6.7, 'compile_verify_sec': 1.21, 'total_sec': 23.33}` |
| `006` | 89.8% (86/93) | 40.0% (25/100) | 93.3% (100/88) | `{'ocr_sec': 8.1, 'vec_sec': 3.1, 'sem_sec': 0.08, 'compile_verify_sec': 2.3, 'total_sec': 13.7}` |
| `007` | 93.8% (93/95) | 0.0% (0/0) | 0.0% (0/0) | `{'ocr_sec': 12.37, 'vec_sec': 3.57, 'sem_sec': 0.1, 'compile_verify_sec': 3.09, 'total_sec': 19.31}` |
| `008` | 93.6% (90/97) | 0.0% (0/0) | 0.0% (0/0) | `{'ocr_sec': 11.92, 'vec_sec': 3.09, 'sem_sec': 0.1, 'compile_verify_sec': 2.48, 'total_sec': 17.77}` |
| `009` | 76.2% (77/76) | 0.0% (0/0) | 86.5% (95/79) | `{'ocr_sec': 8.68, 'vec_sec': 3.5, 'sem_sec': 0.24, 'compile_verify_sec': 0.95, 'total_sec': 13.51}` |
| `010` | 68.6% (76/62) | 17.2% (63/10) | 97.1% (94/100) | `{'ocr_sec': 27.75, 'vec_sec': 5.29, 'sem_sec': 0.66, 'compile_verify_sec': 1.47, 'total_sec': 35.42}` |

## Semantic Class Hits & FP-Class Audit
- **`001`** (`architectural`, Sem=81.70%): FP-CLASSES: none
  - GT hits: grid:88%, single_leaf_door:80%, double_leaf_door:93%, stairs:72%, glass:70%, wall:69%, concrete_column:100%
- **`002`** (`architectural`, Sem=61.62%): FP-CLASSES: none
  - GT hits: grid:78%, single_leaf_door:94%, double_leaf_door:94%, elevator:53%, stairs:50%, opening:68%, glass:0%, wall:57%
- **`003`** (`architectural`, Sem=78.49%): FP-CLASSES: none
  - GT hits: grid:92%, single_leaf_door:99%, double_leaf_door:70%, elevator:68%, stairs:74%, glass:67%, wall:80%
- **`004`** (`architectural`, Sem=41.39%): FP-CLASSES: none
  - GT hits: grid:80%, single_leaf_door:86%, double_leaf_door:81%, elevator:75%, stairs:43%, sink:6%, urinal:22%, squat_toilet:42%, other_plumbing_fixture:23%, table:0%, sofa:0%, opening:0%, glass:11%, wall:52%, concrete_column:100%
- **`005`** (`architectural`, Sem=33.20%): FP-CLASSES: none
  - GT hits: grid:52%, single_leaf_door:63%, double_leaf_door:71%, elevator:51%, stairs:45%, sink:13%, urinal:0%, toilet:48%, bathtub:32%, squat_toilet:11%, other_plumbing_fixture:0%, table:0%, chair:13%, bed:35%, opening:0%, glass:42%, wall:51%, concrete_column:72%
- **`006`** (`structural_hybrid`, Sem=72.50%): FP-CLASSES: none
  - GT hits: stairs:90%, drain:78%, glass:68%, wall:40%, concrete_column:71%, concrete_beam:89%
- **`007`** (`structural_foundation`, Sem=85.66%): FP-CLASSES: none
  - GT hits: grid:89%, wall:71%, concrete_column:89%, foundation:94%
- **`008`** (`structural_beam_rebar`, Sem=91.76%): FP-CLASSES: none
  - GT hits: concrete_column:91%, concrete_beam:92%, rebar:92%
- **`009`** (`structural_steel`, Sem=54.36%): FP-CLASSES: none
  - GT hits: grid:97%, opening:17%, wall:0%, concrete_column:70%, steel_column:65%, concrete_beam:73%, steel_beam:59%, rebar:56%
- **`010`** (`structural_steel`, Sem=48.82%): FP-CLASSES: none
  - GT hits: grid:95%, opening:6%, concrete_column:62%, concrete_beam:57%, steel_beam:60%, rebar:13%

## Text Diagnostics (Worst Recall / Unmatched Samples)
- **`010`**: Text F1=91.29% (P=95.6%, R=87.4%, TP=7775, FP=360, FN=1123)
  - Unmatched GT sample: `-@(1740,2115,em=16), L@(2814,1025,em=10,a=-90), 9@(2814,1018,em=10,a=-90), (@(2814,1015,em=10,a=-90), )@(2814,1009,em=10,a=-90), 1@(2814,991,em=10,a=-90), @@(2822,1015,em=10,a=-90), L@(2744,539,em=10,a=-90), 0@(2744,515,em=10,a=-90), 8@(2752,533,em=10,a=-90)`
  - Unmatched Pred sample: `B@(865,1666,em=9,a=-90), B@(1535,1671,em=12,a=-90), B@(2551,725,em=12,a=-90), <@(2237,748,em=8,a=-90), 5@(868,704,em=12,a=-90), 0@(868,700,em=12,a=-90), 0@(2245,1645,em=11,a=-90), 8@(2952,540,em=11,a=-90), <@(1708,1134,em=16,a=-90), 6@(2851,533,em=15,a=-90)`
- **`009`**: Text F1=94.25% (P=96.7%, R=91.9%, TP=1213, FP=41, FN=107)
  - Unmatched GT sample: `X@(2357,887,em=12,a=-90), X@(2284,887,em=12,a=-90), X@(2505,381,em=12,a=-90), G@(2773,306,em=12), Z@(2552,306,em=12), G@(2329,306,em=12), X@(2105,305,em=12), Z@(2111,305,em=12), G@(3634,910,em=12), X@(2578,1293,em=12,a=-90)`
  - Unmatched Pred sample: `0@(1132,1651,em=22), 0@(1132,85,em=22), (@(1966,935,em=9,a=-90), 0@(1966,918,em=9,a=-90), 0@(2103,798,em=11), 1@(2109,798,em=11), (@(2129,798,em=11), 0@(2147,798,em=11), B@(2771,307,em=6), V@(3836,627,em=12)`
- **`003`**: Text F1=94.62% (P=100.0%, R=89.8%, TP=123, FP=0, FN=14)
  - Unmatched GT sample: `1@(3116,2764,em=26), M@(707,2348,em=17), 1@(716,2348,em=17), M@(3491,1921,em=17,a=-90), 1@(3491,1913,em=17,a=-90), M@(1644,2300,em=17), 4@(1653,2300,em=17), M@(2057,2300,em=17), 4@(2065,2300,em=17), M@(2501,2300,em=17)`
- **`005`**: Text F1=96.12% (P=97.2%, R=95.0%, TP=496, FP=14, FN=26)
  - Unmatched GT sample: `4@(862,81,em=21), H@(88,680,em=21), 1@(4057,775,em=21), H@(4052,680,em=21), .@(1968,744,em=13), 1@(2155,2133,em=21), 1@(2162,2133,em=21), -@(3818,576,em=13,a=-90), C@(1320,826,em=13), -@(1325,826,em=13)`
  - Unmatched Pred sample: `.@(943,823,em=8), I@(1596,1398,em=22,a=-90), A@(1596,1389,em=22,a=-90), N@(1596,1353,em=22,a=-90), W@(1596,1340,em=22,a=-90), A@(1596,1315,em=22,a=-90), 1@(1244,1395,em=9,a=-90), 0@(1244,1385,em=9,a=-90), 0@(1244,1380,em=9,a=-90), 0@(1651,645,em=60)`
- **`002`**: Text F1=96.87% (P=98.8%, R=95.0%, TP=170, FP=2, FN=9)
  - Unmatched GT sample: `上@(3000,1370,em=43,a=15), 上@(1697,1076,em=43,a=15), .@(2348,1236,em=32,a=15), .@(2361,1187,em=32,a=15), N@(195,338,em=56), 1@(1485,111,em=48), F@(926,297,em=48), E@(828,656,em=48), F@(4053,1111,em=48)`
  - Unmatched Pred sample: `F@(828,656,em=43), |@(2359,1188,em=34,a=16)`
- **`008`**: Text F1=97.09% (P=99.0%, R=95.2%, TP=2881, FP=29, FN=144)
  - Unmatched GT sample: `(@(1679,2283,em=23), 1@(1686,2283,em=23), )@(1692,2283,em=23), K@(1823,2304,em=23,a=-90), L@(1823,2293,em=23,a=-90), 2@(1655,2472,em=23), B@(1669,2472,em=23), ;@(1697,2472,em=23), (@(1193,3654,em=23), 2@(1199,3654,em=23)`
  - Unmatched Pred sample: `6@(2241,970,em=21), |@(1186,367,em=20,a=-90), $@(1890,2338,em=25,a=-90), ,@(2830,1039,em=21), Φ@(1855,368,em=27,a=-90), -@(1773,1313,em=22), 日@(1429,1859,em=20,a=-90), L@(3039,915,em=23), 6@(3058,2708,em=32), k@(3071,2708,em=32)`
- **`004`**: Text F1=97.28% (P=97.6%, R=97.0%, TP=161, FP=4, FN=5)
  - Unmatched GT sample: `下@(413,1504,em=15), 上@(486,1504,em=15), 1@(2154,2522,em=44), 多@(2274,707,em=24), 1@(3025,2378,em=20)`
  - Unmatched Pred sample: `事@(2274,707,em=27), D@(2215,1766,em=20), 用@(2074,1246,em=25), A@(1568,846,em=16)`
- **`001`**: Text F1=98.89% (P=100.0%, R=97.8%, TP=89, FP=0, FN=2)
  - Unmatched GT sample: `1@(2102,1898,em=45), 上@(2355,605,em=16)`
- **`007`**: Text F1=99.66% (P=99.8%, R=99.5%, TP=2339, FP=5, FN=11)
  - Unmatched GT sample: `1@(441,3314,em=17), Z@(775,2419,em=17), -@(781,2419,em=17), 3@(2972,3759,em=17), 1@(3034,3314,em=17), 1@(3826,3654,em=17), 1@(3486,2413,em=17), 0@(2062,777,em=14), 5@(2401,665,em=14,a=-90), Z@(1542,641,em=17)`
  - Unmatched Pred sample: `$@(2970,3758,em=15), p@(2064,776,em=12), 3@(2400,664,em=13,a=-90), P@(2089,785,em=15,a=-90), 2@(774,2418,em=15)`
- **`006`**: Text F1=99.70% (P=99.6%, R=99.8%, TP=501, FP=2, FN=1)
  - Unmatched GT sample: `上@(1955,1288,em=20)`
  - Unmatched Pred sample: `C@(1113,1701,em=12), 上@(1950,1290,em=41)`

## Anti-Leakage & Dataset Integrity Audit
- **Overall**: **PASS**
- **Dataset SHA256 (`AI4E-2026-public-png2svg/`)**: PASS (113 files verified; mod=0, miss=0, add=0)
- **Code Audit**: 10 files scanned | critical=0 | warnings=0
