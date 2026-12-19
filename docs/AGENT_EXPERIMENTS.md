# DeepSeek 参与工程图重建的对照实验

**结论**　先让系统提出完整的构件和备选分段，再判断笔画的归属。公开 10 题上，这项改动将 Full 从 **86.294 提到 86.745**，将 Offline 从 **86.066 提到 86.517**，均为 4 升、6 平。两条线各自新增的 0.451 分用本地几何规则也能复现。DeepSeek 能在上下文不同、几何相同的合成图上纠正误判，这批公开题还不能证明新增模型调用优于几何规则。

[按部件重建](../experiments/results/agent_deepseek_lift/results.json) · [直接问类别](../experiments/results/agent_deepseek_ownership/results.json) · [先问物理关系](../experiments/results/agent_deepseek_relations/results.json) · [离线复现](#5-复现)

现有默认入口不变。单图增加 `--fit-lifts` 重建已确认的轿厢、配重和有像素证据的门扇。`--lift-roles` 还会处理被误归到电梯的井壁、梯段和柱框，已包含前者。这两个开关本身均不请求模型。离线处理使用 `--no-vlm` 或第 5 节的本地批处理。独立的 Terra 入口见 [README](../README.md)。

## 1. 同一条轨迹上的三个检查点

[逐题成绩](../experiments/results/agent_v1/report.md) · [原始数字和分类 F1](../experiments/results/agent_v1/results.json) · [试验轮](../experiments/results/agent_pilot/report.md)

下表使用公开样题随附的原生评分程序。总分先取每题输出的两位小数，再算均值。每个配置均为 10/10 合规，新增误报语义类为 0。这里的“误报类”为参考中完全不存在却被预测的目标类别，不代表每条线都标对了。表中模型请求数为 10 张图的总计，阶段间累计，不能相加。

| 配置 | 均分 | 最低 | 图元 | 语义 | 渲染 | 文字 | 秒/图 | 模型请求 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Offline | 86.066 | 79.91 | 84.508 | 75.408 | 99.867 | 96.648 | 24.1 | 0 |
| Full | 86.294 | 80.57 | 84.475 | 76.171 | 99.867 | 96.786 | 40.9 | 72 |
| A 全图路由 | 86.066 | 79.91 | 84.508 | 75.408 | 99.867 | 96.648 | 28.6 | 10 |
| B 追加区域操作 | 86.093 | 79.91 | 84.508 | 75.504 | 99.867 | 96.648 | 37.1 | 20 |
| C 追加反馈和回退 | 86.245 | 80.57 | 84.510 | 76.007 | 99.867 | 96.648 | 58.2 | 49 |

Full 和 A、B、C 向已配置的网关请求的模型 ID 均为 `deepseek/deepseek-v4.1-flash`。Full 沿用原并发审校，包含 1 次重试。A、B、C 使用有调用上限的 Python 工具循环，每个决策最多一个请求。对照组计时包括子进程启动，实验组从开始重建计到对应检查点。旧报告中的 86.30 属于另一轮 Full。

- **A** 在原始图元生成后、任何语义预测前读取原图和 OCR。模型可选建筑、基础、混凝土梁配筋、钢结构及混合结构、建筑与标高混合五种处理方式。低置信度回到自动分类。这轮 10 张的选择与自动分类相同。
- **B** 向模型展示网格化的原图和当前语义图。它自己选区域，可以重扫、补平行线、检查楼梯或找车位。单次作用范围不超过半张图。窗口外图元只作上下文。模型有机会发现原检测器未提名的物体。
- **C** 每轮给出最新状态、工具反馈和可选的局部特写，模型可放大、命名线组、识别重复图形、采用其他几何拟合或回到旧版本。全图选择与自动分类分歧时会从原图元重跑备选方案。每张图本轮至多 5 次调用，单轮至多 4 个动作。

原图、OCR、图元、提示词、响应和输出按阶段分离。操作使用工具名和图元 ID，模型不能执行任意代码。编辑作用于副本，严格检查失败或输入墨迹 4 像素 F1 相对起点下降超过 0.05 个百分点会回退。该检查无法发现类别错误。所有公开图先完成推理再评分，参考图和成绩不进入决策。

## 2. 怎样解释这组结果

1. 初版 C 只有 84.637。公开题 007 的基础平面被局部房间算法引入错误类别，损失 7.48 分。010 的钢与混凝土混合结构被选为纯混凝土梁，损失 7.68 分。后续要求结构图上的建筑重扫必须有局部房间证据，并向模型明确混合结构的处理方式。两题的大幅回退消失。这两轮使用同一批样题，属于开发集迭代，不能当独立测试。
2. 修复后 C 相比 Offline 为 4 升、4 降、2 平。005、006、010 分别增加 1.03、0.79、0.72 分，003 减少 0.53 分。总体渲染和文字分没有变化，主要差异来自语义。样本小，且只有一次正式在线轨迹，微小均值差不足以判定孰优。
3. [无模型的全部 CAD 候选](../experiments/results/agent_fit_control/results.json)只改变公开题 005 和 010，均分 86.251。该对照检查模型从已存在的拟合方案中选择的价值，不等于启用系统中所有算法。C 与这个对照各题表现仍有差异。
4. [只对全图算法选择隐藏 OCR](../experiments/results/agent_route_probe/results.json)时，几何路由得到 77.662，VLM 直接看图得到 83.686，恢复 6.024 分。只有路由阶段看不到 OCR，后续图元提取、语义和文字输出共用原始 OCR。模型恢复了 006 和 008，在 009 仍选错，在 010 只恢复一部分。完整路由为 86.066。这是人为制造的缺失条件。
5. 公开样题的均分和初赛榜分不能换算。图元、语义、渲染、文字权重分别为 40%、30%、20%、10%。即使输入像素与输出重合，线段被拆得过细、圆弧被替换成多段线或增加不存在的类别，依然会失分。

### 逐步复算 C 的变化

对每张图，从最终采用的版本沿父版本回溯到 A，重新评分未列在 A、B、C 表中的中间 SVG。下表只计入最后保留的步骤，贡献按 10 题平均。[逐步得分记录](../experiments/results/agent_v1/attribution.json)

| 步骤 | 均分变化 | 观察 |
|---|---:|---|
| 全图算法选择 | 0.000 | 所有题与自动选择相同 |
| B 的首轮区域操作 | +0.027 | 006 增加 0.53，002 减少 0.18 |
| C 继续重扫 | +0.006 | 006 增加 0.05，009 增加 0.02，004 减少 0.01 |
| C 直接命名放大线组 | −0.028 | 003 减少 0.49，006 增加 0.21 |
| C 启用现有拟合候选 | +0.174 | 005 的两步增加 0.28 与 0.74，010 增加 0.72 |
| 合计 | **+0.179** | 从 86.066 到 86.245 |

这个分解依赖实际执行顺序。前一轮改动可能让后面的部分候选失效，相邻步骤的分差不能直接解释为撤掉某个模块后的分差。结合全开拟合对照，最值得扩充的是能提出正确物体和几何分段的候选来源。

### 只改变选区位置

[选区对照](../experiments/results/agent_region_control/results.json)保留 B 的工具、次数、顺序与选区大小，改变选区位置。回放原位置时，10 张 SVG 全部与 B 逐字节相同。A 为 86.066，模型选区为 86.093，镜像到另一侧为 86.088，按未分类线段密度选区为 86.100。后两者仍沿用模型的工具计划。公开样本中看不到模型定位优势。

在读完成绩后为每张图选最高分，A、B、C 能到 86.329，比单独 C 多 0.084。再纳入 Offline、Full、全开拟合和两种替代选区，总共 8 个现有输出，逐图挑选也只有 86.356，比 Full 多 0.062。这是[事后对照](../experiments/results/agent_v1/attribution.json)，只能描述这批输出留给选择器的空间。线上无法知道正确分数。

### 多少语义遗漏源于图元缺失

[评分后诊断](../experiments/results/agent_v1/gaps.json)使用官方匹配结果。Offline 匹配 16,705 个规范化图元，预测中另有 2,293 个未匹配。参考侧有 3,604 个图元完全未匹配，其中线段 2,694、圆弧 725、圆 185。

按评分器归一化后的可见区间累计，语义漏报量为 5,818.581。其中 **2,868.914（49.31%）** 来自整条没有配对的参考图元。这个比例衡量语义漏报的构成，不能直接换算为比赛分。只改变标签无法为缺失的几何建立匹配。诊断脚本独立于推理，在预测完成后读取公开参考，只输出汇总量，未向重建器提供参考图元或坐标。

### 把命名权交给模型会怎样

从未分类图元提取重复图案。每张最多看 12 组，每组分别抽取首个和空间最远的实例，第二次重新排列行序。展示原图和红色待识别笔画，隐藏旧分类与上次回答。两次高置信选择同一类，且笔画双向覆盖、轴网和结构保护检查通过，才尝试传播。10 张图有 16 组，其中 10 组有符合条件的笔画。

| 方案 | 均分 | 语义 F1 | 改标签的图元数 |
|---|---:|---:|---:|
| 保留原标签 | 86.066 | 75.408 | 0 |
| 组内严格多数票 | 86.069 | 75.418 | 4 |
| [DeepSeek 限定目标类](../experiments/results/agent_blind_public/scores.json) | 86.066 | 75.408 | 0 |
| [回放相同回答，放宽目标类](../experiments/results/agent_deepseek_expanded/scores.json) | 85.961 | 75.057 | 114 |
| [先辨认红线功能再选择类](../experiments/results/agent_deepseek_stroke_role/scores.json) | 86.014 | 75.236 | 62 |

首组与最后一组各发出 16 次请求，中间一组只回放。放宽类别后，007 中构件旁的尺寸线被改成 70 条基础和 44 条混凝土柱，总分从 93.27 降到 92.22。加入笔画功能判断后，007 恢复，004 中 62 条蹲便器笔画被改成小便器，该题少了 0.52。三组均严格合规 10/10、误报类为 0。高置信的一致回答仍可能错，已存在类别间的混淆也不会触发误报类检查。

## 3. 从标签转向构件重建

### 先查图形结构，再给每条线分配归属

[电梯重建器](../experiments/png2svg_kit/agent_lift.py)在语义赋值前，从原始线段查找对角线。校正图纸角度后，分别验证四条边、两条对角线和内部留白，再搜索四周的闭合配重框、两扇门的间隙或重叠轨迹。每条新线均须有输入墨迹支持，只替换整段落入拟合范围的线，保护穿过局部的轴网线。已占用图元发生冲突会跳过。离线应用还要求至少两条轿厢笔画得到原检测器支持。

DeepSeek 看全图、文字与旋正的局部原图，给出对象类型、配重侧和入口侧，坐标全部由像素测量确定。15 个带叉矩形分 7 次请求完成，无请求失败。模型将 12 个判为电梯，另 3 个未采用。在 004 两次把配重和入口放在同侧。严格策略放弃整组，联合策略只保留能验证的部件。

| Offline 起步的配对对照 | 总分 | 图元 | 语义 | 变化题数 |
|---|---:|---:|---:|---:|
| 原始 | 86.066 | 84.508 | 75.408 | 0 |
| 模型方向，只改已有线的标签 | 86.121 | 84.508 | 75.593 | 3 |
| 同一方向判断，加几何重建 | 86.367 | 84.753 | 76.086 | 3 |
| 模型与像素逐部件联合确认 | 86.452 | 84.824 | 76.273 | 4 |
| 只按几何拟合 | 86.452 | 84.824 | 76.273 | 4 |
| 几何加原检测器佐证 | 86.452 | 84.824 | 76.273 | 4 |

后三行在 10 张图上逐字节相同。新增 12 组轿厢与配重、8 组门扇，共以 184 条线替换 144 条原图元。相同部件拟合叠加在全开 CAD 候选上，从 86.251 到 86.637，叠加在冻结的 Full 上从 86.294 到 86.680。全程使用同一批原始未分类线段和已保存的决策，开始时用保存的图元和文字重发 SVG，检查与原基线字节一致。

### 重建后留下的笔画属于谁

[归属判断](../experiments/png2svg_kit/agent_ownership.py)只处理已确认轿厢附近、原先也标记为电梯、这次却未被真实部件采用的线段。过滤短小噪声后，002 和 005 共 10 组 41 条符合条件。每行显示原图和红色笔画，不展示先前判断。两轮各请求 4 次，输入的 4 张拼图逐字节一致。Full 和 Offline 也共用各轮判断，全程只有这两张图在这一步发生变化。

| 重建后再处理 | 从 Offline 出发 | 从 Full 出发 |
|---|---:|---:|
| 保留原有剩余线标签 | 86.452 | 86.680 |
| 全部归为一般标注 | 86.502 | 86.732 |
| 全部归为墙 | 86.511 | 86.739 |
| DeepSeek 直接回答类别 | 86.483 | 86.711 |
| DeepSeek 先判断固定围护、活动部件等物理关系 | **86.517** | **86.745** |
| 本地按方向、邻接与闭合形状判断 | **86.517** | **86.745** |

第一次回答把部分明确描述为井道隔墙的笔画仍归为电梯。第二次改问“如果移走可动设备，哪些线仍固定在楼板上”，将 35 条归墙、2 条归楼梯、4 条归混凝土柱，与几何判定输出完全相同。按 Full 为起点，002 增加 1.83，003 增加 1.60，004 增加 0.46，005 增加 0.62，另 6 张不变。均分增加 0.451，最低仍为 80.57，图元 84.791、语义 77.256、渲染 99.868、文字 96.786，10/10 合规，误报类 0。

原始 Full 已用 DeepSeek，新增几何开关无需再发请求。这里的 86.745 是在当轮冻结 Full 上的配对评测，重新运行 Full 会受到 OCR、模型与后端波动影响。开发和评估都看过这十题，结果不可视为独立测试或隐藏集预测。

## 4. 图面用途能否阻止误改

[专项分支](../experiments/png2svg_kit/agent_focus.py)先看全图、OCR 和未标注重复图案，选择是否寻找停车区域、环形桌椅和十字圆符号。再给独立复核提供全图与局部的原始笔画，不传入第一次回答。旋转仅用于预览。在[公开题](../experiments/results/agent_deepseek_public/results.json)上有 10 次搜索，三个工具没有产生可用提案，全部输出和 Offline 一致。

为测试上下文，制作 9 对几何相同、用途描述不同的合成图，涵盖停车与储物、餐桌与风机、灯具与地漏。加 3 张带双对角线的电梯井作反例，共 21 张。先复用同一次搜索的图像、提示和完整回答，再改变复核问题，要求先判断用途与局部构造是否一致。每行采用相同的原始几何与检测器先验。

| 条件 | 全开工具 | DeepSeek 看局部和上下文 | DeepSeek 先验证用途 | 验证用途后的错误 |
|---|---:|---:|---:|---|
| 只给图像 | 12/21 | [19/21](../experiments/results/agent_deepseek_context_vision/results.json) | [21/21](../experiments/results/agent_deepseek_purpose_vision/results.json) | 无 |
| 图像与理想 OCR | 12/21 | [18/21](../experiments/results/agent_deepseek_context_ocr/results.json) | [21/21](../experiments/results/agent_deepseek_purpose_ocr/results.json) | 无 |
| 更换标题，旋转 30°、45°、75°，只给图像 | 12/21 | [16/21](../experiments/results/agent_deepseek_transfer_vision/results.json) | [20/21](../experiments/results/agent_deepseek_transfer_purpose/results.json) | 漏掉 75° 车位图 |

原问题常将地漏误判为普通符号。更换标题后仍有一次搜索说“看见”却没有提供证据，按规则跳过。数字表示是否正确决定启用工具，不按比赛评分。六组实验共 135 次实际请求，无失败，不能将合成图上的收益外推到隐藏集。

这轮离线对照采用本地批处理。共用分类器已将每个 OCR 项分开匹配，避免把相邻尺寸和直径误拼成钢筋代号，并区分门编号与钢梁代号。当多轴网图纸上的弧线分布很分散时，允许在轴网边界以外继续识别。这些改动会影响普通 Offline 和 Full。本节的离线候选使用 OCR、ONNX、几何和原检测器佐证，不读取任何大模型的判断。首投、实验记录、初赛输入和候选包均在被 Git 忽略的工作目录中。本地墨迹校验无法判断十字符号的用途，`--keep-marks` 可单独回退该工具。

## 5. 复现

仓库保留公开样题和合成实验的汇总指标。后文的 `--replay` 命令需要本机先前保存的模型回答和相同版本的中间文件，原始响应、图纸、权重及比赛提交文件均不随代码发布。没有这些本地记录时，可直接使用下方的单图离线重建与测试命令。

下列命令在仓库根目录执行。沿用已有的 Python 环境、ONNX 权重、原版公开数据和评分环境。默认全部离线，需新建输出目录。记录的服务模型 ID 为 `deepseek/deepseek-v4.1-flash`，通过项目已配置的 HTTPS 网关调用。服务端权重无法从响应独立核实。模型实验只允许已校验的公开题或程序生成的合成输入。

```bash
set -eu
mkdir -p experiments/workspaces
lab=$(mktemp -d "$PWD/experiments/workspaces/reproduce.XXXXXXXX")
export LD_LIBRARY_PATH=$(printf '%s:' "$PWD"/.venv-tools/lib/python3.12/site-packages/nvidia/*/lib)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=3
public=AI4E-2026-public-png2svg
work=experiments/workspaces/agent_lab
inputs="$work/public_inputs"
offline="$work/offline"
full="$work/full"
runs=experiments/results
py=.venv-tools/bin/python
scripts=experiments/scripts
python3 "$scripts/bench_v4.py" --mode audit
"$py" -m unittest discover -s experiments/tests
```

### 从一张 PNG 直接重建

下面的命令从图像开始自动处理，不需要已有推理记录。重新跑 OCR 后字符位置和字号可能变化。

```bash
"$py" experiments/png2svg_kit/pipeline_v4.py \
  "$public/003/input/drawing.png" "$lab/003.svg" --work-dir "$lab/one" \
  --ocr-ver v4 --vec-ver v4 --sem-ver v4 --no-vlm --lift-roles
```

### 构件与笔画归属

配对评测默认使用本机保存的 `public_inputs`、`offline` 和 `full` 文件夹。未保留 Full 中间文件时，去掉 `--full "$full"` 只验证其他组。重新生成准备文件可运行 `"$py" "$scripts/run_local_drawings.py" "$public" --prepare --prepared "$lab/input"`。原始输入、OCR、原图元、清单和预览均参与回放校验，另一次准备得到的清单可能不同。此时不要把两轮混做一次精确复现。

```bash
"$py" "$scripts/bench_agent_lift.py" --prepared "$inputs" --full "$full" \
  --replay "$runs/agent_deepseek_lift" --out "$lab/lift" --score
for arm in ownership relations; do
  flags=()
  if [[ "$arm" == relations ]]; then flags+=(--relations); fi
  "$py" "$scripts/bench_agent_ownership.py" --prepared "$inputs" --full "$full" \
    --replay "$runs/agent_deepseek_$arm" --out "$lab/$arm" "${flags[@]}"
done
"$py" "$scripts/bench_agent_all_tools.py" "$public" --prepared "$inputs" \
  --out "$lab/local_public" --lift-roles
```

这三组真实模型实验已回放并重新计算全部成绩，结果文件完全相同。最后一项独立运行本地批处理，10 张输出与笔画归属实验中 `rules` 一列逐字节一致。

### 路由、区域、反馈与误差来源

```bash
python3 "$scripts/bench_agent.py" --replay "$runs/agent_v1" --out "$lab/abc"
"$py" "$scripts/bench_agent_regions.py" --base "$lab/abc" --out "$lab/regions" --cpu
"$py" "$scripts/bench_fit_control.py" --offline "$offline" --out "$lab/fit"
python3 "$scripts/bench_agent_attribution.py" --run "$lab/abc" --out "$lab/steps.json" \
  --fit "$lab/fit/results.json" --regions "$lab/regions/results.json"
.venv-scorer/bin/python "$scripts/bench_agent_gaps.py" \
  --svgs "$offline/svgs" --out "$lab/gaps.json"
"$py" "$scripts/bench_visual_routes.py" --offline "$offline" \
  --replay "$runs/agent_route_probe" --out "$lab/routes"
```

A、B、C 回放使用归档时的 Offline 和 Full 对照，已复核 49 个决策、30 个阶段的 SVG 和全部总分、分项及分类 F1。旧试验轮的提示不同，仅存档。单图入口 `pipeline_agent.py` 提供 `--mode route`、`--mode regions`、`--mode agent`。指定 `--replay` 使用对应记录的模式及预算。该实验入口的 `--live` 仅接受校验通过的原始公开题。

### 命名与用途复核

```bash
"$py" "$scripts/run_local_drawings.py" "$public" --prepared "$inputs" \
  --replay "$runs/agent_deepseek_public" --out "$lab/public"
for arm in blind_public deepseek_expanded deepseek_stroke_role; do
  flags=()
  if [[ "$arm" != blind_public ]]; then flags+=(--expand); fi
  if [[ "$arm" == deepseek_stroke_role ]]; then flags+=(--stroke-role); fi
  "$py" "$scripts/bench_agent_symbols.py" "$public" --prepared "$inputs" \
    --replay "$runs/agent_$arm" --out "$lab/$arm" "${flags[@]}" --score-public
done
for arm in context_vision context_ocr purpose_vision purpose_ocr transfer_vision transfer_purpose; do
  flags=()
  if [[ "$arm" == *purpose* ]]; then flags+=(--purpose); fi
  if [[ "$arm" == *ocr ]]; then flags+=(--text); fi
  if [[ "$arm" == transfer* ]]; then flags+=(--transfer); fi
  "$py" "$scripts/bench_agent_context.py" "${flags[@]}" \
    --replay "$runs/agent_deepseek_$arm" --out "$lab/$arm"
done
```
