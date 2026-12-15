# PNG2SVG v4 核心架构设计、评分陷阱与工程复盘

本文档沉淀从 v0（裸 Agent）迭代到 v4（10 题均分 **76.32**、A/B 均分 **79.66**）过程中的关键发现、底层算法原理与高代价踩坑记录，供初赛（20 题）与复赛（90 题内网评测）长期复用。

---

## 一、官方评分核心机制与隐藏陷阱（必读）

总分（0–100）由 4 项加权组成（源码见 `AI4E-2026-public-png2svg/001/selftest/scorer/svg_scorer_core.py`）：
- **40% 矢量图元 F1**：按 `LINE / ARC / CIRCLE` 分类做 1-to-1 匹配（空间容差 `tau = 4.0px`）。
- **30% 语义 Macro F1**：在 `union(GT_classes, Pred_classes)`（30 类目标构件，不含 `annotation`）上取宏平均。
- **20% 渲染几何 F1**：剔除 `<text>` 后以 4px 双向覆盖率计算像素 F1。
- **10% 文字 F1**：逐字符匹配（锚点距离 `≤ 0.5×em`、字号在 `[0.5×, 2.0×]`、旋转角误差 `≤ 30°`，结构题启用 `rebar_text_normalization`）。

### 踩坑记录 1：语义 Macro F1 的“单类误报灾难”
- 若 GT 有 7 类，预测多报 1 个不存在的类，分母立刻从 7 变 8，仅此一项就会把语义 Macro F1 直接打掉 ~12.5%（总分白丢 3–4 分）。
- **工程铁律**：宁可漏报不确定类，绝不盲标；任何新类别进入最终 SVG 必须通过“高置信门控 / 两阶段滞后 / VLM 双确认”。v4 在全量 10 题做到 **0 误报类** 是语义分从 21.3% 跃升至 54.2% 的前提。

### 踩坑记录 2：过长线段引发的“语义 FP 爆炸”（Overshoot Trap）
- 在 `semantic_coverage_metrics` 中，匹配上的预测线段按 **GT 线段长度单位** 归一化投影（`t = proj / gt_length`）。
- 当一条过合并的 `1487px` 水平标注/轴线因 `≤ 4px` 容差错误匹配到一根 `8.8px` 的 45° 标注短斜线（或两条断裂半轴线中的第二段去匹配短标注线）时，**单条线段就会瞬间注入 60–170 个语义 FP 单位**（曾导致 `001_ext2` 的 `wall` 出现 493 FP、`004_ext2` 的 `grid` F1 被砸到 6.0%）。
- **根治方案**：
  1. 跨白像素逆渲染切分（绝不跨空白合并）；
  2. 用 4 象限检测精准还原 45°/135° 短斜线，让短斜线以 `0.5px` 距离优先匹配 GT 短斜线；
  3. 用精确 Chan-TLS 协方差合并修复长轴线的 1–5px 微断裂，避免整条轴线被拆成两段导致第二段去错配短线（`007` 过长冲突由此从 168 降至 6）。

### 踩坑记录 3：Playwright Chromium 评测超时 & ONNX CUDA 动态库路径
- 直接跑 `selftest.py --native` 时，Playwright 自带无头 Chrome 易在 `--dump-dom` 卡死 60s。**解法**：务必注入 `SVG_TEXT_BROWSER=/usr/bin/google-chrome-stable`（单题降到 ~3s）。
- `onnxruntime-gpu` 通过 pip 安装的 `nvidia-cudnn-cu13` / `nvidia-cublas` `.so` 位于 `.venv-tools/lib/python3.12/site-packages/nvidia/*/lib/`，运行时需加进 `LD_LIBRARY_PATH`（`png2svg_v4.ts` 与 `bench_v4.py` 均已自动拼接），并保留 CUDA OOM 自动回退 CPU 的兜底逻辑。

---

## 二、为什么放弃“自由单 Agent”，转向“重离线引擎 + 固定并发 VLM”

实测数据给出明确结论：
- **裸通用单 Agent（DeepSeek + bash）**：`001`、`008` 均在 900s 超时 0 分，`004` 耗时 18.7 分钟仅 48.57 分。LLM 本质不擅长 4px 级几何测量与数千图元手工打标。
- **v3 扩展单 Agent（开放 bash）**：`008_ext3` 仍陷入 14 轮写探索脚本的死循环直到 480s 超时，LLM 净增分为 `+0.00`。
- **v4 架构（重离线引擎 + 固定并发 VLM 审校 + 受限 Pi 扩展）**：
  - 离线引擎（`ocr_v4` + `vectorize_v4` + `semantic_v4`）直接将 10 题均分拉至 **76.27**；
  - `vlm_reviewer.py` 零 bash、1 轮并发发出“全局误报门控 + 1–4 张 Set-of-Mark 对比拼图审校 + OCR 低置信拼图纠错”，仅耗 **12s / $0.00143**，100% JSON 合法解析，实现正增益（**76.32**，Text 95.94%，0 误报类）；
  - `png2svg_v4.ts` 禁用自由 `bash/write/edit` 并设轮次预算，Pi 仅用 **4–6 轮 / 58–88s / $0.0069** 就在 `001/004/008` 拿到 **79.66 均分**（较 v3 提分 +11.76、提速 5–12×、省费 85%+）。

---

## 三、v4 四大核心模块技术要点

### 1. OCR 与文字掩膜（`ocr_v4.py`，10 题 Text F1 `82.79% → 95.77%`）
- **30ms 自适应缩放**：统计非长线连通域高度分布，自动选择 `1.5×`（常规）、`1.85×`（小字/混合）或 `2.35×` 竖排（且 `scale ≥ 2.0` 用 `INTER_LINEAR` 消除双三次振铃伪影）。
- **CTC 单字框 + 零串扰墨迹投影**：解决混合字号大标题（如 `地下室平面图 1:100`）按整框均分导致的字符偏移 > 0.5×em 失分问题；每个字符独立输出 `(cx, cy, font_size, angle)`，编译器按真实旋转角计算 SVG baseline 偏移。
- **任意角度 & 去边框轴号识别**：支持 `0° / -90° / +90° / ±15° / +45° / +105°` 真实阅读角；对轴号圆扣除外圆环后独立识别内部 `1–4` 字符。
- **双阶段精确文字掩膜 (`build_cc_text_mask_v4`)**：先按单字框擦除，再按阅读轴向整框擦除粘连多字块（解决钢筋/梁标注 `KL29(1A)` 字符粘连漏擦导致的下游线段 FP），同时保护 28px 正交长线、17px 45° 斜线与小圆环（文字擦除率 93.9%，几何损伤仅 0.08%）。

### 2. 第一性原理矢量化（`vectorize_v4.py` + `micro_arc.py`，10 题 Prim F1 `66.98% → 76.26%`）
- **暗脊分离 (`dark_ridge_mask`)**：1.5px 抗锯齿 CAD 光栅中，间距仅 2–3px 的平行线（三线窗、双墙）线芯灰度 `0–65`，中间 1px 亮谷灰度 `95–170`。保留亮谷避免细化前粘连。
- **先配对、后剪毛刺的切向连续追踪**：在 `sknw` 骨架图交叉点优先配对反向共线边，再剪除未配对的孤立死胡同毛刺。
- **Chan-TLS 精确连续线段合并 + 固定角 bin 空间哈希**：避免 45° 交叉斜线导致的锯齿倾角偏置与大画布原点杠杆臂误差，并缝合长轴线 1–5px 微断裂。
- **4 象限交叉短斜线 & `DIMBLK=DOT` 实心圆点**：精准恢复 45°/135° 标注短斜线，及 `006` 等图纸中的 `r=2.6–3.4px` 实心圆点（`006` 圆 F1 从 8% → **93.3%**，100% 精度）。
- **2× 局部 ROI 微圆弧与圆角恢复 (`micro_arc.py`)**：对 1× 矢量化残差紧凑区域局部 2× 放大提取微圆弧、圆角与洁具短线，并用长粗线平行鬼影护栏防止误报。单图纯 CPU 仅 **~2.06s**。

### 3. 纯 ONNX + 几何语义引擎（`semantic_v4.py` + `vector_features.py`，10 题 Sem F1 `21.33% → 54.11%`，0 FP）

#### 关键实证发现：Voxel51 / FloorPlanCAD 开源权重类索引错位表
开源权重 `mudasir13cs/floorcad-yolov8n-{detect,seg}` 基于 `Voxel51/FloorPlanCAD` 训练（`detect` 验证集 `mAP50=0.770`），但 Voxel51 转换器在映射 FloorPlanCAD 原始 `1..35` 类别 ID 时引入了系统性偏移。经对照 `SymPointV2` 官方类别表与 5 张建筑图实测混淆矩阵，已 100% 确认真实对应关系并固化于 `semantic_v4.py`：

| YOLO 权重中 ID | YOLO 错误类名 | 真实 FloorPlanCAD 含义 | 竞赛 30 类映射 | 实测纯度 & 用途 |
|---:|---|---|---|---|
| `11` | `double_door` | #1 single door | `single_leaf_door` | 高纯度自动预标 |
| `23` | `sliding_door` | #2 double door | `double_leaf_door` | 85–87% 自动预标 |
| `13` | `escalator` | #27 toilet | `toilet` | **100% 纯** 自动预标 |
| `28` | `toilet` | #25 squat toilet | `squat_toilet` | **100% 纯** 自动预标 |
| `25` | `squat_toilet` | #23 bath tub | `bathtub` | **100% 纯** 自动预标 |
| `18` | `parking` | #28 stairs | `stairs` | 81–93% 自动预标 |
| `7` | `class_31` | #29 elevator | `elevator` | Seg 自动预标 / Det 提示 |
| `12` | `elevator` | #26 urinal | `urinal` | 高阈自动预标 + 提示 |
| `0` / `22` | `bath` / `sink` | #19 sink | `sink` | 80%+ 自动预标 |
| `3` | `bed` | #12 bed | `bed` | 高阈自动预标 |
| `6` | `chair` | #13 chair | `chair` | Seg 高阈自动预标 |
| `26` | `stair` | #7 window | `glass` | 仅作视觉信号/提示 |
| `29` | `tv_cabinet` | #11 sofa | `sofa` | 仅作视觉信号/提示 |

#### 语义架构核心设计
- **多尺度 `(448, 640, 960)` ONNX `Seg+Det` 两阶段 Canny 滞后融合**：Stage A 用严门槛确认图纸中真实存在的构件类（锁死 0 FP 类）；Stage B 仅对 Stage A 已确认的类放宽阈值与紧凑包含范围拉高实例召回。
- **建筑几何物理分析**：原图垂直灰度截面法识别三/四线窗（`glass`）、全局最优镜像门配对（`single/double_leaf_door`）、轴网偏移与窗共线墙传播（`wall`）。
- **5 类结构子型引擎**：自动区分 `architectural` / `structural_foundation` / `structural_hybrid` / `structural_steel` / `structural_beam_rebar`，覆盖同心阶梯独基（`007` foundation **94%**）、梁交点闭合柱/齐平 U/L 柱（`007` 89%, `008` 80%）、U/Z 弯钩与横箍钢筋（`008` rebar **92%**）、平行+共线钢梁区格传播（`009` steel_beam **50%**）、交叉/斜线填充洞口（`opening`）。

### 4. 固定并发 VLM 审校（`vlm_reviewer.py`）
- **Pass 1 并发执行**：`ThreadPoolExecutor` 同时触发 Global Gatekeeper（总览图 + 语义彩图 + 各类风险表）、1–4 张 6 格 `CONTEXT | TARGET RED` 对比拼图审校器、OCR 低置信复核拼图。
- **反误报保护链**：
  - `risk=low & mean_conf ≥ 0.80` 核心类禁止总览误删；
  - 多实例 ONNX 洁具（`pcnt ≥ 20, mconf ≥ 0.55`）与 `structural_steel` 受保护免受全局误删；
  - 引入离线未检出的全新语义类需满足双确认门槛；
  - 已高饱和的离线 `rebar`（`pcnt ≥ 80, risk=low`）拒绝中低置信度增量追加；
  - 混合聚类回写时按图元几何类型二次过滤（门仅标弧+门扇、基础仅标正交框等）。
