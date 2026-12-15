# PNG2SVG v4 Verification Report — `v55_offline` (`--mode offline`)

## Headline Summary (Official `selftest.py --native`)
- **Minimum** 79.91 | **Bottom four mean** 80.63
- **Tasks Scored**: 10/10 | **Strict Valid**: 10/10 (0 violations required)
- **Audit Status**: PASS

| Metric | v3 Baseline | Current Run | Delta (v4 - v3) |
|---|---:|---:|---:|
| **Total Score** | 61.34 | **86.07** | **+24.73** |
| Primitive F1 (40%) | 66.98% | 84.51% | +17.53 |
| Semantic Macro F1 (30%) | 21.33% | 75.41% | +54.08 |
| Rendered Geo F1 (20%) | 99.35% | 99.87% | +0.52 |
| Text F1 (10%) | 82.79% | 96.65% | +13.86 |
| Mean Latency (s/img) | 9.30s | 23.62s | +14.32s |
| Mean Cost ($/img) | $0.00000 | $0.00000 | — |
| Total FP-Only Classes | 1 | 0 | -1 |

## Per-Task Breakdown
| Task | Type | Total (Δ) | Prim (Δ) | Sem (Δ) | Rend (Δ) | Text (Δ) | Strict | FP Classes | Time | Cost |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `001` | architectural | **90.36** (+21.16) | 88.44 (+15.27) | 83.66 (+43.88) | 99.96 (+0.64) | 98.89 (+17.57) | 1 | none | 14.5s | $0 |
| `002` | architectural | **82.07** (+23.18) | 77.80 (+17.36) | 71.02 (+43.47) | 99.78 (+0.78) | 96.87 (+30.39) | 1 | none | 16.5s | $0 |
| `003` | architectural | **89.20** (+16.48) | 89.14 (+12.74) | 80.30 (+34.89) | 99.93 (+0.14) | 94.62 (+8.91) | 1 | none | 16.9s | $0 |
| `004` | architectural | **83.30** (+30.18) | 80.01 (+28.00) | 71.97 (+55.51) | 99.86 (+0.87) | 97.28 (+21.46) | 1 | none | 33.6s | $0 |
| `005` | architectural | **79.97** (+29.05) | 78.86 (+30.34) | 62.69 (+50.27) | 99.88 (+1.45) | 96.40 (+15.37) | 1 | none | 35.2s | $0 |
| `006` | structural_hybrid | **87.47** (+18.11) | 90.04 (+5.73) | 71.61 (+50.63) | 99.99 (+0.07) | 99.70 (+6.10) | 1 | none | 13.9s | $0 |
| `007` | structural_foundation | **93.27** (+34.73) | 93.82 (+20.38) | 85.94 (+85.62) | 99.97 (+0.36) | 99.66 (+8.22) | 1 | none | 18.9s | $0 |
| `008` | structural_beam_rebar | **94.54** (+20.41) | 93.38 (+8.50) | 91.80 (+55.34) | 99.73 (+0.09) | 97.09 (+3.92) | 1 | none | 18.1s | $0 |
| `009` | structural_steel | **80.57** (+23.77) | 77.83 (+12.82) | 66.85 (+59.68) | 99.77 (+0.05) | 94.25 (+7.20) | 1 | none | 15.6s | $0 |
| `010` | structural_steel | **79.91** (+30.18) | 75.76 (+24.13) | 68.24 (+61.47) | 99.80 (+0.74) | 91.72 (+19.40) | 1 | none | 52.9s | $0 |

## Comparison vs v3+Pi DeepSeek A/B (`001`, `004`, `008`)
| Task | v3 Offline | v3+Pi DeepSeek | Current v4 | Δ vs v3+Pi |
|---|---:|---:|---:|---:|
| `001` | 69.20 | 74.08 | **90.36** | **+16.28** |
| `004` | 53.12 | 55.49 | **83.30** | **+27.81** |
| `008` | 74.13 | 74.13 | **94.54** | **+20.41** |

## Primitive Breakdown by Type (LINE / ARC / CIRCLE)
| Task | LINE F1 (P/R) | ARC F1 (P/R) | CIRCLE F1 (P/R) | Stage Timings |
|---|---|---|---|---|
| `001` | 87.8% (92/84) | 88.6% (84/94) | 98.5% (97/100) | `{'ocr_sec': 5.61, 'vec_sec': 2.36, 'sem_sec': 3.35, 'revec3x_sec': 0.0, 'block_sec': 1.43, 'compile_verify_sec': 0.81, 'total_sec': 13.65}` |
| `002` | 76.3% (74/79) | 88.5% (85/92) | 100.0% (100/100) | `{'ocr_sec': 6.54, 'vec_sec': 2.96, 'sem_sec': 2.92, 'revec3x_sec': 0.0, 'block_sec': 1.95, 'compile_verify_sec': 1.14, 'total_sec': 15.62}` |
| `003` | 88.6% (85/92) | 82.2% (75/91) | 100.0% (100/100) | `{'ocr_sec': 6.4, 'vec_sec': 2.67, 'sem_sec': 3.66, 'revec3x_sec': 0.0, 'block_sec': 2.14, 'compile_verify_sec': 1.19, 'total_sec': 16.16}` |
| `004` | 80.3% (87/74) | 78.9% (86/73) | 82.0% (82/82) | `{'ocr_sec': 7.51, 'vec_sec': 3.44, 'sem_sec': 11.16, 'revec3x_sec': 0.1, 'block_sec': 9.18, 'compile_verify_sec': 1.23, 'total_sec': 32.76}` |
| `005` | 78.9% (84/75) | 81.5% (95/72) | 52.3% (92/36) | `{'ocr_sec': 10.79, 'vec_sec': 4.72, 'sem_sec': 11.68, 'revec3x_sec': 0.33, 'block_sec': 5.41, 'compile_verify_sec': 1.27, 'total_sec': 34.35}` |
| `006` | 89.8% (86/93) | 40.0% (25/100) | 93.3% (100/88) | `{'ocr_sec': 8.11, 'vec_sec': 3.09, 'sem_sec': 0.08, 'revec3x_sec': 0.0, 'block_sec': 0.02, 'compile_verify_sec': 1.67, 'total_sec': 13.11}` |
| `007` | 93.8% (93/95) | 0.0% (0/0) | 0.0% (0/0) | `{'ocr_sec': 12.25, 'vec_sec': 3.64, 'sem_sec': 0.1, 'revec3x_sec': 0.0, 'block_sec': 0.03, 'compile_verify_sec': 1.86, 'total_sec': 18.07}` |
| `008` | 93.6% (90/97) | 0.0% (0/0) | 0.0% (0/0) | `{'ocr_sec': 11.99, 'vec_sec': 3.13, 'sem_sec': 0.37, 'revec3x_sec': 0.0, 'block_sec': 0.02, 'compile_verify_sec': 1.65, 'total_sec': 17.33}` |
| `009` | 77.8% (78/77) | 0.0% (0/0) | 89.2% (93/86) | `{'ocr_sec': 8.84, 'vec_sec': 3.57, 'sem_sec': 0.51, 'revec3x_sec': 0.0, 'block_sec': 0.81, 'compile_verify_sec': 0.95, 'total_sec': 14.79}` |
| `010` | 76.2% (78/75) | 46.8% (64/37) | 97.1% (94/100) | `{'ocr_sec': 42.15, 'vec_sec': 5.5, 'sem_sec': 1.35, 'revec3x_sec': 0.0, 'block_sec': 1.25, 'compile_verify_sec': 1.57, 'total_sec': 52.12}` |

## Semantic Class Hits & FP-Class Audit
- **`001`** (`architectural`, Sem=83.66%): FP-CLASSES: none
  - GT hits: grid:97%, single_leaf_door:80%, double_leaf_door:93%, stairs:74%, glass:70%, wall:72%, concrete_column:100%
- **`002`** (`architectural`, Sem=71.02%): FP-CLASSES: none
  - GT hits: grid:87%, single_leaf_door:94%, double_leaf_door:96%, elevator:53%, stairs:61%, opening:72%, glass:49%, wall:56%
- **`003`** (`architectural`, Sem=80.30%): FP-CLASSES: none
  - GT hits: grid:95%, single_leaf_door:99%, double_leaf_door:75%, elevator:68%, stairs:79%, glass:72%, wall:75%
- **`004`** (`architectural`, Sem=71.97%): FP-CLASSES: none
  - GT hits: grid:86%, single_leaf_door:86%, double_leaf_door:81%, elevator:75%, stairs:63%, sink:93%, urinal:41%, squat_toilet:81%, other_plumbing_fixture:53%, table:74%, sofa:59%, opening:71%, glass:60%, wall:55%, concrete_column:100%
- **`005`** (`architectural`, Sem=62.69%): FP-CLASSES: none
  - GT hits: grid:75%, single_leaf_door:75%, double_leaf_door:81%, elevator:51%, stairs:60%, sink:74%, urinal:69%, toilet:74%, bathtub:57%, squat_toilet:88%, other_plumbing_fixture:44%, table:72%, chair:62%, bed:43%, opening:0%, glass:74%, wall:53%, concrete_column:74%
- **`006`** (`structural_hybrid`, Sem=71.61%): FP-CLASSES: none
  - GT hits: stairs:90%, drain:78%, glass:68%, wall:35%, concrete_column:70%, concrete_beam:89%
- **`007`** (`structural_foundation`, Sem=85.94%): FP-CLASSES: none
  - GT hits: grid:89%, wall:71%, concrete_column:89%, foundation:94%
- **`008`** (`structural_beam_rebar`, Sem=91.80%): FP-CLASSES: none
  - GT hits: concrete_column:91%, concrete_beam:92%, rebar:92%
- **`009`** (`structural_steel`, Sem=66.85%): FP-CLASSES: none
  - GT hits: grid:97%, opening:41%, wall:53%, concrete_column:70%, steel_column:65%, concrete_beam:72%, steel_beam:61%, rebar:77%
- **`010`** (`structural_steel`, Sem=68.24%): FP-CLASSES: none
  - GT hits: grid:95%, opening:52%, concrete_column:71%, concrete_beam:64%, steel_beam:60%, rebar:67%

## Text Diagnostics (Worst Recall / Unmatched Samples)
- **`010`**: Text F1=91.72% (P=95.2%, R=88.5%, TP=7872, FP=396, FN=1026)
  - Unmatched GT sample: `-@(1740,2115,em=16), L@(2814,1025,em=10,a=-90), 9@(2814,1018,em=10,a=-90), (@(2814,1015,em=10,a=-90), )@(2814,1009,em=10,a=-90), 1@(2814,991,em=10,a=-90), @@(2822,1015,em=10,a=-90), L@(2744,539,em=10,a=-90), 0@(2744,515,em=10,a=-90), 8@(2752,533,em=10,a=-90)`
  - Unmatched Pred sample: `B@(865,1666,em=9,a=-90), B@(1535,1671,em=12,a=-90), B@(2551,725,em=12,a=-90), <@(2237,748,em=8,a=-90), 5@(868,704,em=12,a=-90), 0@(868,700,em=12,a=-90), 0@(2245,1645,em=11,a=-90), 8@(2952,540,em=11,a=-90), <@(1708,1134,em=16,a=-90), 6@(2851,533,em=15,a=-90)`
- **`009`**: Text F1=94.25% (P=96.7%, R=91.9%, TP=1213, FP=41, FN=107)
  - Unmatched GT sample: `X@(2357,887,em=12,a=-90), X@(2284,887,em=12,a=-90), X@(2505,381,em=12,a=-90), G@(2773,306,em=12), Z@(2552,306,em=12), G@(2329,306,em=12), X@(2105,305,em=12), Z@(2111,305,em=12), G@(3634,910,em=12), X@(2578,1293,em=12,a=-90)`
  - Unmatched Pred sample: `0@(1132,1651,em=22), 0@(1132,85,em=22), (@(1966,935,em=9,a=-90), 0@(1966,918,em=9,a=-90), 0@(2103,798,em=11), 1@(2109,798,em=11), (@(2129,798,em=11), 0@(2147,798,em=11), B@(2771,307,em=6), V@(3836,627,em=12)`
- **`003`**: Text F1=94.62% (P=100.0%, R=89.8%, TP=123, FP=0, FN=14)
  - Unmatched GT sample: `1@(3116,2764,em=26), M@(707,2348,em=17), 1@(716,2348,em=17), M@(3491,1921,em=17,a=-90), 1@(3491,1913,em=17,a=-90), M@(1644,2300,em=17), 4@(1653,2300,em=17), M@(2057,2300,em=17), 4@(2065,2300,em=17), M@(2501,2300,em=17)`
- **`005`**: Text F1=96.40% (P=97.8%, R=95.0%, TP=496, FP=11, FN=26)
  - Unmatched GT sample: `4@(862,81,em=21), H@(88,680,em=21), 1@(4057,775,em=21), H@(4052,680,em=21), .@(1968,744,em=13), 1@(2155,2133,em=21), 1@(2162,2133,em=21), -@(3818,576,em=13,a=-90), C@(1320,826,em=13), -@(1325,826,em=13)`
  - Unmatched Pred sample: `.@(943,823,em=8), I@(1596,1398,em=22,a=-90), A@(1596,1389,em=22,a=-90), N@(1596,1353,em=22,a=-90), W@(1596,1340,em=22,a=-90), A@(1596,1315,em=22,a=-90), 1@(1244,1395,em=9,a=-90), 0@(1244,1385,em=9,a=-90), 0@(1244,1380,em=9,a=-90), Q@(2332,346,em=13)`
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
- **Code Audit**: 21 files scanned | critical=0 | warnings=0
