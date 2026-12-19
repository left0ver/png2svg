# PNG2SVG v4 — 工程图纸矢量重建混合架构

面向阿里云天池 **532537（第二届国际工程智能大赛 · 工程智能图模 CAD+ 赛道 — 工程图纸矢量重建 PNG2SVG）** 的离线高精重建与并发 VLM 审校系统。

主流程用 ONNX 和计算几何恢复可编辑图元，可选 VLM 审校。另提供模型直接选算法、选区域、看反馈并回退的实验入口。各版本分数来自 **10 张公开样题**，不能直接推算初赛排名或分数。输入图的墨迹覆盖率只用于检查几何变化。

### 模型参与重建的对照实验

公开 10 题配对评测中，重建电梯部件并重新判断附近笔画的归属后，**Offline 从 86.066 提到 86.517，Full 从 86.294 提到 86.745**。两条路线都是 4 题提高、6 题持平。新增的 0.451 分中，重建部件贡献 0.386，修正周围笔画贡献 0.065。让 DeepSeek 判断物理关系与使用几何规则得到相同的 SVG，尚未观察到新增模型调用的独立收益。

默认流程保持原样。单图可用 `pipeline_v4.py --no-vlm --lift-roles` 在本机启用两步，或用 `--no-vlm --fit-lifts` 只重建部件。Full 的数字来自冻结的历史推理。本节的 DeepSeek 实验只使用公开样题或合成数据。另有独立的 [Terra 运行入口](experiments/scripts/run_terra.py)，需要显式选择联网推理或离线回放。

同轮全图算法选择 A 为 86.066，追加区域工具 B 为 86.093，反馈迭代 C 为 86.245。离线启用全部预计算 CAD 候选的对照为 86.251。

[实验结论与离线复现](docs/AGENT_EXPERIMENTS.md) · [分部件重建](experiments/results/agent_deepseek_lift/results.json) · [笔画归属](experiments/results/agent_deepseek_relations/results.json) · [A、B、C 逐题成绩](experiments/results/agent_v1/report.md)

---

## 一、核心评测成绩（官方 `selftest.py --native` 实测）

### v55 通用 CAD 范式升级（最新推荐版本）

**10 题官方原生总分：`v55_full = 86.30`（最低 `80.44`，均高于 `80`）/ `v55_offline = 86.07`（最低 `79.91`），严格合规 `10/10`，误报语义类 `0`，无任何模型训练、零硬编码特化。**

- 较 `v54`（`82.53` full / `82.24` offline）总分提升 **`+3.77`** / **`+3.83`**；较工作区基线 `v61`（`85.75` full / `85.53` offline）总分继续稳定提升 **`+0.55`** / **`+0.54`**。
- [v55 完整版官方报告](experiments/results/v55_full/report.md) · [v55 离线版官方报告](experiments/results/v55_offline/report.md)

### v61 工作区前序基线

**十题最低 80.13，均分 85.75，严格合规 10/10。** 离线版最低 78.84，均分 85.53。

[构件对照图、模型消融和复现方法](experiments/results/v61_full/analysis.md) · [完整模型版报告](experiments/results/v61_full/report.md) · [离线版报告](experiments/results/v61_offline/report.md)

### 1. 同配置 A/B 演进（`001` / `004` / `008` · `pi` + `deepseek/deepseek-v4.1-flash`）

| 题目 | 裸 Agent (v0) | v2 扩展 | v3 扩展 | **v4 扩展 (`png2svg_v4.ts`)** | 较 v3 提分 | v4 轮数 / 耗时 / 总费用 |
|---|---:|---:|---:|---:|---:|---|
| `001` (建筑) | `0.00` (900s超时) | `63.96` | `74.08` | **`83.00`** | **+8.92** | 4 轮 / 58.2s / $0.0040 |
| `004` (高密建筑) | `48.57` (1125s) | `54.80` | `55.49` | **`63.79`** | **+8.30** | 5 轮 / 80.8s / $0.0082 |
| `008` (梁配筋) | `0.00` (900s超时) | `0.00` | `74.13` | **`92.20`** | **+18.07** | 6 轮 / 87.9s / $0.0083 |
| **3 题均值** | `16.19` | `39.59` | `67.90` | **`79.66`** | **+11.76** | **5.0 轮 / 75.6s / $0.0069** |

### 2. 全量 10 道公开题（`001`–`010`）演进实测

| 版本 / 模式 | 总分 (Δ vs v3) | 图元 F1 (40%) | 语义 Macro F1 (30%) | 渲染 F1 (20%) | 文字 F1 (10%) | 严格合规 | 误报语义类 | 均值耗时 / 费用 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v3 离线基线 | `61.34` | 66.98% | 21.33% | 99.35% | 82.79% | 10/10 | 1 | 9.30s / $0 |
| v4.1 并发定向 Hunt (`--vlm`) | `76.56` (+15.22) | 76.26% | 55.04% | 99.77% | 95.94% | 10/10 | 0 | 32.41s / $0.00156 |
| v53 纯离线 (`--no-vlm`) | `80.64` (+19.30) | 78.82% | 64.95% | 99.85% | 96.58% | 10/10 | 0 | 19.87s / $0 |
| v53 完整 VLM (`--vlm`) | `80.85` (+19.51) | 78.82% | 65.59% | 99.85% | 96.74% | 10/10 | 0 | 38.17s / $0.00429 |
| **v54 纯离线 (`--no-vlm`)** | **`82.24`** (+20.90) | **80.11%** | **68.53%** | **99.86%** | **96.65%** | **10/10** | **0** | **21.37s / $0** |
| **v54 完整 VLM (`--vlm`)** | **`82.53`** (+21.19) | **80.11%** | **69.46%** | **99.86%** | **96.79%** | **10/10** | **0** | **39.98s / $0.00431** |
| v61 纯离线 (`--no-vlm`) | `85.53` (+24.19) | — | — | — | — | 10/10 | 0 | — |
| v61 完整 VLM (`--vlm`) | `85.75` (+24.41) | — | — | — | — | 10/10 | 0 | — |
| **v55 纯离线 (`--no-vlm`)** | **`86.07`** (+24.73) | **84.51%** | **75.41%** | **99.87%** | **96.65%** | **10/10** | **0** | **23.62s / $0** |
| **v55 完整 VLM (`--vlm`)** | **`86.30`** (+24.96) | **84.51%** | **76.17%** | **99.87%** | **96.73%** | **10/10** | **0** | **43.45s / $0.00198** |

#### v55 逐题实测（vs `v54 Full`，`10/10` 全正增益、零误报类）

| 题目 | 图纸类型 | v54 Full | v55 Offline | **v55 Full (Δ vs v54 Full)** | Prim F1 | Sem F1 | Rend F1 | Text F1 | v55 核心通用改进 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `001` | architectural | 90.13 | 90.36 | **`90.36`** (+0.23) | 88.44% | 83.66% | 99.96% | 98.89% | 1D 踏步楼梯精修 (`stairs: 72%→74%`) + 轴号圆切线毛刺剔除 |
| `002` | architectural (15°旋转) | 80.68 | 82.07 | **`82.13`** (+1.45) | 77.80% | 71.23% | 99.78% | 96.87% | 旋转 De-rotate 1D 楼梯 (`stairs: 48%→61%`) + 孤立门叶恢复 + 碎弧缝合闭圆 (`CIRCLE: 100%`) |
| `003` | architectural | 88.71 | 89.20 | **`89.20`** (+0.49) | 89.14% | 80.30% | 99.93% | 94.62% | 1D 踏步楼梯 + 双扇孤立门叶标签恢复 (`2door: 70%→75%`) + 碎弧缝合闭圆 (`CIRCLE: 100%`) |
| `004` | architectural (15类) | 72.67 | 83.30 | **`82.91`** (+10.24) | 80.03% | 70.66% | 99.86% | 97.28% | 多实例中值共识块 4× 矢量化 (`sink: 93%`) + 踏步不对称外墙定位 1D 楼梯 (`stairs: 64%`) + 接待台/VLM 桌椅护栏 |
| `005` | architectural (18类) | 67.60 | 79.97 | **`81.16`** (+13.56) | 78.90% | 66.40% | 99.88% | 97.05% | 多实例中值共识块 (`squat_toilet: 88%`, `sink: 74%`) + 1D 楼梯 + 空心双线门扇四边重建 (`1door: 75%`, `2door: 81%`) |
| `006` | structural_hybrid | 88.37 | 87.47 | **`88.38`** (+0.01) | 90.04% | 74.64% | 99.99% | 99.70% | 零回归稳态 |
| `007` | structural_foundation | 93.28 | 93.27 | **`93.28`** (+0.00) | 93.82% | 85.94% | 99.97% | 99.74% | 零回归稳态 |
| `008` | structural_beam_rebar | 94.54 | 94.54 | **`94.54`** (+0.00) | 93.38% | 91.80% | 99.73% | 97.09% | 零回归最高分 (`concrete_column/beam/rebar: 91–92%`) |
| `009` | structural_steel | 77.12 | 80.57 | **`80.44`** (+3.32) | 77.83% | 66.40% | 99.77% | 94.33% | 端封口核心筒并行墙轨切分 (`wall: 53%`) + 标准圆/碎弧恢复 + 轴号圆切线剔除 (`CIRCLE: 89.2%`) |
| `010` | structural_steel | 72.23 | 79.91 | **`80.63`** (+8.40) | 75.76% | 70.65% | 99.80% | 91.70% | 纯解析无训练吊筋评分 (`score_analytical_hanger`) + 稳定 VLM 审校 (`Sem: 70.65%`) |

- 详见官方验证报告：[v55_full/report.md](experiments/results/v55_full/report.md) 与 [v55_offline/report.md](experiments/results/v55_offline/report.md)（历史基线：[v61_full/report.md](experiments/results/v61_full/report.md)、[v54_full/report.md](experiments/results/v54_full/report.md)）。
- 防泄露与数据集完整性审计：**PASS**（`AI4E-2026-public-png2svg/` `113/113 SHA256` 完好，`21` 核心代码文件扫描 `critical=0 warnings=0`，`13/13` 单元测试通过）。

---

## 二、目录结构

```text
.
├── AI4E-2026-public-png2svg/         # 官方 10 题公开数据集与 selftest（严格只读，SHA256 已校验）
├── docs/
│   ├── ARCHITECTURE_AND_LESSONS.md   # 核心架构设计、评分陷阱、Voxel51类偏移表与避坑指南
│   └── ROADMAP_TO_85_PLUS.md         # 冲冠路线图（剩余扣分拆解与优化方案）
├── experiments/
│   ├── models/                       # 离线纯 ONNX 权重（总计 25MB，零 PyTorch）
│   │   ├── floorcad-yolov8n-detect/floorcad-yolov8n-detect.onnx  (12MB)
│   │   └── floorcad-yolov8n-seg/floorcad-yolov8n-seg.onnx        (13MB)
│   ├── png2svg_kit/                  # v4 入口与 v55 通用 CAD 重建、候选审校引擎
│   │   ├── ocr_v4.py                 # Stage 1: 多角度 GPU/CPU OCR + 抑线 3.1× 极小竖字补召回 + 几何误字过滤
│   │   ├── vectorize_v4.py           # Stage 2: 暗脊分离 + 倾斜空心横墙保真 + 大半径共圆扫掠/同心双轨弧梁恢复
│   │   ├── micro_arc.py              # Stage 2b: 2× 局部 ROI 微圆弧/圆角/洁具恢复
│   │   ├── vector_features.py        # Stage 3a: 旋转不变几何、折线板洞、连续排洞条带与钢筋特征库
│   │   ├── semantic_v4.py            # Stage 3b: 轴网骨架优先剥离、双态窗墙切分、拉扣沙发/花洒排/蹲便隔间、多尺度 ONNX 融合
│   │   ├── self_template.py          # P0: 去长线/去字 D4 对称单图自相似模板挖掘（离线 + VLM 后置传播）
│   │   ├── revec_local.py            # P1-B: Stage 4b 语义引导 3× 局部 ROI 圆角与窄内沿精矢量化
│   │   ├── cad_blocks.py             # Stage 4c: CAD 构件级重建编排入口（洁具/家具/楼梯/门扇/圆/结构）
│   │   ├── consensus_blocks.py       # v55 P0: 去轴网多实例 D4 中值对齐共识块 + 4× 干净矢量原型实例化
│   │   ├── cad_stairs.py             # v55 P1: 旋转校正 1D 踏步投影 + 踏步侧对称护栏墙识别 + RANSAC 折断线楼梯重建
│   │   ├── cad_doors.py              # v55 P1: 孤立门弧恢复 + 全图空心双线门扇四边重建 + DoG 四分之一圆弧检测
│   │   ├── cad_circles.py            # v55 P1: 共圆碎弧缝合 + 标准轴号圆恢复 + 纯圆环切线毛刺剔除
│   │   ├── cad_structure.py          # 结构图增强（纯解析吊筋评分 `score_analytical_hanger`、端封口、排洞条带）
│   │   ├── cad_structural_p2.py      # v55 P2: 成对 `shaft_end` 间核心筒/剪力墙轨道分割与 `wall` 标签解锁
│   │   ├── cad_review.py             # 候选重建应用与 VLM 审校协调器
│   │   ├── cad_tools.py              # CLI 构件交互式精修工具
│   │   ├── svg_compiler_v4.py        # 严格 UTF-8 SVG 编译器（:.3f 亚像素共线精度）+ CairoSVG 4px 渲染校验
│   │   ├── vlm_reviewer.py           # Stage 4: 固定预算并发 VLM 审校器 + 几何触发卫浴区 Hunt + 后置 P0 模板传播
│   │   └── pipeline_v4.py            # 统一 CLI 入口
│   ├── scripts/
│   │   ├── bench_v4.py               # 10 题官方评测与防泄露审计套件
│   │   └── evaluate_task.py          # 单题官方评测与红蓝叠加图生成
│   ├── results/                      # 官方评测报告与 SHA256 基线（含 v61_*）
│   └── v3_10task_sweep.json          # v3 10 题基线参照数据
├── .venv-tools/                      # 运行环境（RapidOCR, onnxruntime-gpu, OpenCV, sknw, CairoSVG）
├── .venv-scorer/                     # 官方 native scorer 环境（配合系统 Chrome）
└── .venv-agent/                      # 隔离沙盒基础 Python 环境
```

---

## 三、快速运行指南

### 1. 纯离线一键重建（零 API 成本，适合断网/快速批跑）
```bash
LD_LIBRARY_PATH=$(printf '%s:' .venv-tools/lib/python3.12/site-packages/nvidia/*/lib) \
  .venv-tools/bin/python experiments/png2svg_kit/pipeline_v4.py \
  AI4E-2026-public-png2svg/001/input/drawing.png ./out_001.svg --no-vlm
```

### 2. 离线引擎 + 并发 VLM 审校（推荐默认模式）
通过环境变量对接任意 OpenAI 兼容多模态模型：
```bash
export PNG2SVG_VLM_BASE_URL="https://<your-endpoint>/v1"
export PNG2SVG_VLM_API_KEY="<your-key>"
export PNG2SVG_VLM_MODEL="<your-vlm-model>"

LD_LIBRARY_PATH=$(printf '%s:' .venv-tools/lib/python3.12/site-packages/nvidia/*/lib) \
  .venv-tools/bin/python experiments/png2svg_kit/pipeline_v4.py \
  AI4E-2026-public-png2svg/001/input/drawing.png ./out_001.svg --vlm
```

### 3. Terra 单图重建与离线回放

[`run_terra.py`](experiments/scripts/run_terra.py) 使用 Sandbase 的 `openai/gpt-6.1-terra` 选择图纸处理分支、复核局部构件并判断笔画归属。联网模式需要通过环境变量 `PNG2SVG_VLM_API_KEY` 提供密钥。它会把派生预览、局部图和 OCR 提示发送到 Sandbase，请只使用允许发送的图纸。输出目录中包含模型回答，请将其保留在本地。

```bash
export LD_LIBRARY_PATH=$(printf '%s:' .venv-tools/lib/python3.12/site-packages/nvidia/*/lib)
image=AI4E-2026-public-png2svg/001/input/drawing.png
run=experiments/workspaces/terra
.venv-tools/bin/python experiments/scripts/run_terra.py "$image" \
  --out "$run" --send-previews-to-sandbase

# 离线回放只读取相同提示与预览对应的缓存，缺少记录时停止
.venv-tools/bin/python experiments/scripts/run_terra.py "$image" \
  --out experiments/workspaces/terra-replay --replay "$run"
```

批量生成后可用 [pack_preliminary.py](experiments/scripts/pack_preliminary.py) 校验来源、文件名、画布、图元与类别并生成 ZIP。打包脚本不会上传文件。

### 4. 官方评分与全量 10 题评测 / 审计
```bash
# 单题官方评分（务必设置 SVG_TEXT_BROWSER 指向系统 Chrome，否则 Playwright 会超时）
SVG_TEXT_BROWSER=/usr/bin/google-chrome-stable \
  .venv-scorer/bin/python AI4E-2026-public-png2svg/selftest/selftest.py 001 ./out_001.svg --native

# 10 题全量离线评测 / 完整 VLM 评测 / 防泄露与数据集完整性审计
python3 experiments/scripts/bench_v4.py --mode audit
python3 experiments/scripts/bench_v4.py --mode offline --run-name my_offline_run
python3 experiments/scripts/bench_v4.py --mode full --run-name my_vlm_run
```

---

## 四、进阶文档
- **[docs/ARCHITECTURE_AND_LESSONS.md](docs/ARCHITECTURE_AND_LESSONS.md)**：评分机制暗坑、Voxel51/FloorPlanCAD 类映射错位实证表、v4 核心算法原理与 Agent 架构选型复盘。
- **[docs/ROADMAP_TO_85_PLUS.md](docs/ROADMAP_TO_85_PLUS.md)**：当前剩余 23.7 分扣分精确分布与冲刺 85+ 的高 ROI 路线图。
