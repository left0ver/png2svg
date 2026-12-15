# PNG2SVG v4 Verification Report — `v61_full` (`--mode full`)

## Headline Summary (Official `selftest.py --native`)
- **Minimum** 80.13 | **Bottom four mean** 80.41
- **Tasks Scored**: 10/10 | **Strict Valid**: 10/10 (0 violations required)
- **Audit Status**: PASS

| Metric | v3 Baseline | Current Run | Delta (v4 - v3) |
|---|---:|---:|---:|
| **Total Score** | 61.34 | **85.75** | **+24.41** |
| Primitive F1 (40%) | 66.98% | 83.73% | +16.75 |
| Semantic Macro F1 (30%) | 21.33% | 75.39% | +54.06 |
| Rendered Geo F1 (20%) | 99.35% | 99.87% | +0.52 |
| Text F1 (10%) | 82.79% | 96.72% | +13.93 |
| Mean Latency (s/img) | 9.30s | 45.02s | +35.72s |
| Mean Cost ($/img) | $0.00000 | $0.00154 | — |
| Total FP-Only Classes | 1 | 0 | -1 |

## Per-Task Breakdown
| Task | Type | Total (Δ) | Prim (Δ) | Sem (Δ) | Rend (Δ) | Text (Δ) | Strict | FP Classes | Time | Cost |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `001` | architectural | **90.13** (+20.93) | 88.07 (+14.90) | 83.41 (+43.63) | 99.96 (+0.64) | 98.89 (+17.57) | 1 | none | 19.4s | $0.0004 |
| `002` | architectural | **80.68** (+21.79) | 75.52 (+15.08) | 69.44 (+41.89) | 99.79 (+0.79) | 96.87 (+30.39) | 1 | none | 32.3s | $0.0016 |
| `003` | architectural | **88.71** (+15.99) | 88.42 (+12.02) | 79.64 (+34.23) | 99.93 (+0.14) | 94.62 (+8.91) | 1 | none | 21.0s | $0.0005 |
| `004` | architectural | **80.60** (+27.48) | 77.45 (+25.44) | 66.41 (+49.95) | 99.86 (+0.87) | 97.28 (+21.46) | 1 | none | 59.1s | $0.0015 |
| `005` | architectural | **80.21** (+29.29) | 77.36 (+28.84) | 65.27 (+52.85) | 99.89 (+1.46) | 97.05 (+16.02) | 1 | none | 87.4s | $0.0024 |
| `006` | structural_hybrid | **88.35** (+18.99) | 90.04 (+5.73) | 74.53 (+53.55) | 99.99 (+0.07) | 99.70 (+6.10) | 1 | none | 32.1s | $0.0010 |
| `007` | structural_foundation | **93.28** (+34.74) | 93.82 (+20.38) | 85.94 (+85.62) | 99.97 (+0.36) | 99.74 (+8.30) | 1 | none | 40.1s | $0.0019 |
| `008` | structural_beam_rebar | **94.54** (+20.41) | 93.38 (+8.50) | 91.80 (+55.34) | 99.73 (+0.09) | 97.09 (+3.92) | 1 | none | 41.0s | $0.0016 |
| `009` | structural_steel | **80.13** (+23.33) | 77.25 (+12.24) | 66.16 (+58.99) | 99.76 (+0.04) | 94.25 (+7.20) | 1 | none | 37.4s | $0.0021 |
| `010` | structural_steel | **80.90** (+31.17) | 75.96 (+24.33) | 71.29 (+64.52) | 99.80 (+0.74) | 91.70 (+19.38) | 1 | none | 80.4s | $0.0026 |

## Comparison vs v3+Pi DeepSeek A/B (`001`, `004`, `008`)
| Task | v3 Offline | v3+Pi DeepSeek | Current v4 | Δ vs v3+Pi |
|---|---:|---:|---:|---:|
| `001` | 69.20 | 74.08 | **90.13** | **+16.05** |
| `004` | 53.12 | 55.49 | **80.60** | **+25.11** |
| `008` | 74.13 | 74.13 | **94.54** | **+20.41** |

## Primitive Breakdown by Type (LINE / ARC / CIRCLE)
| Task | LINE F1 (P/R) | ARC F1 (P/R) | CIRCLE F1 (P/R) | Stage Timings |
|---|---|---|---|---|
| `001` | 87.3% (91/84) | 88.6% (84/94) | 98.5% (97/100) | `{'ocr_sec': 6.28, 'vec_sec': 2.87, 'sem_sec': 3.39, 'vlm_pass1_sec': 4.98, 'revec3x_sec': 0.0, 'block_sec': 0.0, 'compile_verify_sec': 0.83, 'total_sec': 18.45}` |
| `002` | 74.4% (69/80) | 83.3% (76/92) | 95.5% (100/91) | `{'ocr_sec': 6.76, 'vec_sec': 3.05, 'sem_sec': 2.85, 'vlm_pass1_sec': 17.3, 'revec3x_sec': 0.0, 'block_sec': 0.0, 'compile_verify_sec': 1.16, 'total_sec': 31.24}` |
| `003` | 88.1% (85/91) | 78.5% (69/91) | 98.5% (100/97) | `{'ocr_sec': 6.44, 'vec_sec': 2.72, 'sem_sec': 3.64, 'vlm_pass1_sec': 6.0, 'revec3x_sec': 0.0, 'block_sec': 0.0, 'compile_verify_sec': 1.22, 'total_sec': 20.13}` |
| `004` | 78.4% (87/72) | 73.6% (85/65) | 81.0% (82/80) | `{'ocr_sec': 7.75, 'vec_sec': 3.46, 'sem_sec': 11.3, 'vlm_pass1_sec': 30.46, 'revec3x_sec': 0.1, 'block_sec': 3.77, 'compile_verify_sec': 1.29, 'total_sec': 58.26}` |
| `005` | 77.5% (84/72) | 79.8% (94/69) | 52.3% (92/36) | `{'ocr_sec': 11.31, 'vec_sec': 4.82, 'sem_sec': 11.85, 'vlm_pass1_sec': 38.14, 'revec3x_sec': 0.35, 'block_sec': 18.58, 'compile_verify_sec': 1.27, 'total_sec': 86.48}` |
| `006` | 89.8% (86/93) | 40.0% (25/100) | 93.3% (100/88) | `{'ocr_sec': 8.3, 'vec_sec': 3.16, 'sem_sec': 0.08, 'vlm_pass1_sec': 17.82, 'revec3x_sec': 0.0, 'block_sec': 0.01, 'compile_verify_sec': 1.71, 'total_sec': 31.22}` |
| `007` | 93.8% (93/95) | 0.0% (0/0) | 0.0% (0/0) | `{'ocr_sec': 12.63, 'vec_sec': 3.69, 'sem_sec': 0.1, 'vlm_pass1_sec': 20.71, 'revec3x_sec': 0.0, 'block_sec': 0.0, 'compile_verify_sec': 1.92, 'total_sec': 39.24}` |
| `008` | 93.6% (90/97) | 0.0% (0/0) | 0.0% (0/0) | `{'ocr_sec': 13.37, 'vec_sec': 3.19, 'sem_sec': 0.36, 'vlm_pass1_sec': 21.2, 'revec3x_sec': 0.0, 'block_sec': 0.0, 'compile_verify_sec': 1.68, 'total_sec': 39.99}` |
| `009` | 77.2% (77/77) | 0.0% (0/0) | 88.1% (95/82) | `{'ocr_sec': 9.15, 'vec_sec': 3.61, 'sem_sec': 0.51, 'vlm_pass1_sec': 17.07, 'revec3x_sec': 0.0, 'block_sec': 5.06, 'compile_verify_sec': 0.99, 'total_sec': 36.52}` |
| `010` | 76.4% (78/75) | 46.8% (64/37) | 97.1% (94/100) | `{'ocr_sec': 43.78, 'vec_sec': 6.01, 'sem_sec': 1.36, 'vlm_pass1_sec': 18.36, 'revec3x_sec': 0.0, 'block_sec': 8.12, 'compile_verify_sec': 1.61, 'total_sec': 79.5}` |

## Semantic Class Hits & FP-Class Audit
- **`001`** (`architectural`, Sem=83.41%): FP-CLASSES: none
  - GT hits: grid:97%, single_leaf_door:80%, double_leaf_door:93%, stairs:72%, glass:70%, wall:72%, concrete_column:100%
- **`002`** (`architectural`, Sem=69.44%): FP-CLASSES: none
  - GT hits: grid:87%, single_leaf_door:96%, double_leaf_door:94%, elevator:53%, stairs:48%, opening:72%, glass:49%, wall:56%
- **`003`** (`architectural`, Sem=79.64%): FP-CLASSES: none
  - GT hits: grid:95%, single_leaf_door:99%, double_leaf_door:70%, elevator:68%, stairs:74%, glass:72%, wall:80%
- **`004`** (`architectural`, Sem=66.41%): FP-CLASSES: none
  - GT hits: grid:86%, single_leaf_door:86%, double_leaf_door:81%, elevator:75%, stairs:44%, sink:88%, urinal:30%, squat_toilet:77%, other_plumbing_fixture:53%, table:35%, sofa:57%, opening:71%, glass:60%, wall:52%, concrete_column:100%
- **`005`** (`architectural`, Sem=65.27%): FP-CLASSES: none
  - GT hits: grid:75%, single_leaf_door:66%, double_leaf_door:71%, elevator:51%, stairs:47%, sink:72%, urinal:67%, toilet:75%, bathtub:55%, squat_toilet:77%, other_plumbing_fixture:64%, table:73%, chair:65%, bed:51%, opening:64%, glass:74%, wall:53%, concrete_column:74%
- **`006`** (`structural_hybrid`, Sem=74.53%): FP-CLASSES: none
  - GT hits: stairs:90%, drain:78%, glass:68%, wall:42%, concrete_column:81%, concrete_beam:89%
- **`007`** (`structural_foundation`, Sem=85.94%): FP-CLASSES: none
  - GT hits: grid:89%, wall:71%, concrete_column:89%, foundation:94%
- **`008`** (`structural_beam_rebar`, Sem=91.80%): FP-CLASSES: none
  - GT hits: concrete_column:91%, concrete_beam:92%, rebar:92%
- **`009`** (`structural_steel`, Sem=66.16%): FP-CLASSES: none
  - GT hits: grid:97%, opening:41%, wall:47%, concrete_column:70%, steel_column:65%, concrete_beam:72%, steel_beam:61%, rebar:77%
- **`010`** (`structural_steel`, Sem=71.29%): FP-CLASSES: none
  - GT hits: grid:95%, opening:52%, concrete_column:71%, concrete_beam:65%, steel_beam:75%, rebar:70%

## Text Diagnostics (Worst Recall / Unmatched Samples)
- **`010`**: Text F1=91.70% (P=95.3%, R=88.3%, TP=7861, FP=386, FN=1037)
  - Unmatched GT sample: `-@(1740,2115,em=16), L@(2814,1025,em=10,a=-90), 9@(2814,1018,em=10,a=-90), (@(2814,1015,em=10,a=-90), )@(2814,1009,em=10,a=-90), 1@(2814,991,em=10,a=-90), @@(2822,1015,em=10,a=-90), L@(2744,539,em=10,a=-90), 0@(2744,515,em=10,a=-90), 8@(2752,533,em=10,a=-90)`
  - Unmatched Pred sample: `B@(865,1666,em=9,a=-90), B@(1535,1671,em=12,a=-90), B@(2551,725,em=12,a=-90), <@(2237,748,em=8,a=-90), 5@(868,704,em=12,a=-90), 0@(868,700,em=12,a=-90), 0@(2245,1645,em=11,a=-90), 8@(2952,540,em=11,a=-90), <@(1708,1134,em=16,a=-90), 6@(2851,533,em=15,a=-90)`
- **`009`**: Text F1=94.25% (P=96.7%, R=91.9%, TP=1213, FP=41, FN=107)
  - Unmatched GT sample: `X@(2357,887,em=12,a=-90), X@(2284,887,em=12,a=-90), X@(2505,381,em=12,a=-90), G@(2773,306,em=12), Z@(2552,306,em=12), G@(2329,306,em=12), X@(2105,305,em=12), Z@(2111,305,em=12), G@(3634,910,em=12), X@(2578,1293,em=12,a=-90)`
  - Unmatched Pred sample: `0@(1132,1651,em=22), 0@(1132,85,em=22), (@(1966,935,em=9,a=-90), 0@(1966,918,em=9,a=-90), 0@(2103,798,em=11), 1@(2109,798,em=11), (@(2129,798,em=11), 0@(2147,798,em=11), B@(2771,307,em=6), V@(3836,627,em=12)`
- **`003`**: Text F1=94.62% (P=100.0%, R=89.8%, TP=123, FP=0, FN=14)
  - Unmatched GT sample: `1@(3116,2764,em=26), M@(707,2348,em=17), 1@(716,2348,em=17), M@(3491,1921,em=17,a=-90), 1@(3491,1913,em=17,a=-90), M@(1644,2300,em=17), 4@(1653,2300,em=17), M@(2057,2300,em=17), 4@(2065,2300,em=17), M@(2501,2300,em=17)`
- **`002`**: Text F1=96.87% (P=98.8%, R=95.0%, TP=170, FP=2, FN=9)
  - Unmatched GT sample: `上@(3000,1370,em=43,a=15), 上@(1697,1076,em=43,a=15), .@(2348,1236,em=32,a=15), .@(2361,1187,em=32,a=15), N@(195,338,em=56), 1@(1485,111,em=48), F@(926,297,em=48), E@(828,656,em=48), F@(4053,1111,em=48)`
  - Unmatched Pred sample: `F@(828,656,em=43), |@(2359,1188,em=34,a=16)`
- **`005`**: Text F1=97.05% (P=99.6%, R=94.6%, TP=494, FP=2, FN=28)
  - Unmatched GT sample: `4@(862,81,em=21), H@(88,680,em=21), 1@(4057,775,em=21), H@(4052,680,em=21), .@(1968,744,em=13), 1@(2155,2133,em=21), 1@(2162,2133,em=21), -@(3818,576,em=13,a=-90), C@(1320,826,em=13), -@(1325,826,em=13)`
  - Unmatched Pred sample: `.@(943,823,em=8), Q@(2332,346,em=13)`
- **`008`**: Text F1=97.09% (P=99.0%, R=95.2%, TP=2881, FP=29, FN=144)
  - Unmatched GT sample: `(@(1679,2283,em=23), 1@(1686,2283,em=23), )@(1692,2283,em=23), K@(1823,2304,em=23,a=-90), L@(1823,2293,em=23,a=-90), 2@(1655,2472,em=23), B@(1669,2472,em=23), ;@(1697,2472,em=23), (@(1193,3654,em=23), 2@(1199,3654,em=23)`
  - Unmatched Pred sample: `6@(2241,970,em=21), |@(1186,367,em=20,a=-90), $@(1890,2338,em=25,a=-90), ,@(2830,1039,em=21), Φ@(1855,368,em=27,a=-90), -@(1773,1313,em=22), 日@(1429,1859,em=20,a=-90), L@(3039,915,em=23), 6@(3058,2708,em=32), k@(3071,2708,em=32)`
- **`004`**: Text F1=97.28% (P=97.6%, R=97.0%, TP=161, FP=4, FN=5)
  - Unmatched GT sample: `下@(413,1504,em=15), 上@(486,1504,em=15), 1@(2154,2522,em=44), 多@(2274,707,em=24), 1@(3025,2378,em=20)`
  - Unmatched Pred sample: `事@(2274,707,em=27), D@(2215,1766,em=20), 用@(2074,1246,em=25), A@(1568,846,em=16)`
- **`001`**: Text F1=98.89% (P=100.0%, R=97.8%, TP=89, FP=0, FN=2)
  - Unmatched GT sample: `1@(2102,1898,em=45), 上@(2355,605,em=16)`
- **`006`**: Text F1=99.70% (P=99.6%, R=99.8%, TP=501, FP=2, FN=1)
  - Unmatched GT sample: `上@(1955,1288,em=20)`
  - Unmatched Pred sample: `C@(1113,1701,em=12), 上@(1950,1290,em=41)`
- **`007`**: Text F1=99.74% (P=99.8%, R=99.7%, TP=2342, FP=4, FN=8)
  - Unmatched GT sample: `1@(441,3314,em=17), 3@(2972,3759,em=17), 1@(3034,3314,em=17), 1@(3826,3654,em=17), 0@(2062,777,em=14), 5@(2401,665,em=14,a=-90), Z@(1542,641,em=17), 2@(2090,786,em=17,a=-90)`
  - Unmatched Pred sample: `$@(2970,3758,em=15), p@(2064,776,em=12), 3@(2400,664,em=13,a=-90), P@(2089,785,em=15,a=-90)`

## Anti-Leakage & Dataset Integrity Audit
- **Overall**: **PASS**
- **Dataset SHA256 (`AI4E-2026-public-png2svg/`)**: PASS (113 files verified; mod=0, miss=0, add=0)
- **Code Audit**: 15 files scanned | critical=0 | warnings=0
