[XMimic-Lab](../README.md) / [复测结果](validation.md)

# 复测步骤

本页介绍[初次训练的复测流程](validation.md)。在仓库根目录执行命令，先按[复现指南](setup.md)准备本地训练的 600 轮模型、动作文件和环境。仅阅读数据或重画图表无需显卡。

## 直接查看结果

```bash
python3 scripts/validation/check_tables.py
python3 scripts/validation/figures.py results/validation
```

第一条命令只需 Python 3.11 或更新版本，可核对公开表格的完整性、五批统计、21 组后端成绩和配对失败数。第二条从 CSV 重画[扰动测试](../results/validation/stress.svg)、[留出验证](../results/validation/generalization.svg)和[批间波动](../results/validation/repeatability.svg)三幅图。原始动作、权重和逐步状态均保留在本地。

## 建立实验目录

需要 Linux x86_64、Bash、GCC 和 OpenMP、`taskset`。训练和 GPU 评测使用一张 NVIDIA 显卡。脚本将解释器、缓存、权重、结果和日志放在当前项目中，关闭 JAX 显存预分配和远端跟踪。GPU 被其他计算任务占用时，监测脚本会退出。

```bash
v=./scripts/validation/run
d=$("$v" new "$(cat runs/last-600)")
echo "$d"
"$v" "$d" prepare
```

保留输出的绝对路径。换终端时重新定义 `v`，用该路径设置 `d`。每次 `new` 都会生成新的 `runs/validation-…` 目录，前一次结果不会被替换。`prepare` 校验 40 段参考动作及网格，核对全部 441,140 帧的摘要，生成评测缓存、11 个训练子集并编译本地步进器。

## 原生 MuJoCo

```bash
"$v" "$d" native
"$v" "$d" robust
"$v" "$d" report --partial
```

- `native` 从第 250、500、600 轮分别载入策略，执行 40 段完整闭环，再抽取 400 个时刻供 PyTorch 策略核对。
- `robust` 固定第 600 轮，补齐包含基线的 48 组测试。每次只改变一类条件，详见[实验定义](validation.md#扰动测试)。
- `report --partial` 只整理已有的完整结果。各条件的 `clips.csv`、`score.json`、`trace.npz` 分别存储逐段成绩、汇总、逐步状态和动作。中断时可以重跑对应命令，已通过配置和摘要检查的完整任务会跳过。

步进器以 200 Hz 推进各个独立的 MuJoCo 实例，策略以 50 Hz 更新。CPU 实验把 JAX 可见的逻辑核数限制在当前允许范围内的前 8 个，OpenMP 使用 7 个线程。改变可见核数可能改变浮点归约和后续轨迹。少于 8 个逻辑核时以实际可用数量为准。

## 留出训练与上游评测

```bash
"$v" "$d" train
"$v" "$d" warp
"$v" "$d" confirm
```

训练共 11 次，依次留出 5 名受试者或 6 类动作，每次都从头训练 600 轮。相对原始训练，只更换训练数据目录和输出目录。每组记录选入与排除的片段名、训练帧数、打包摘要、训练配置、12 个检查点和显存采样。`train subject1` 可单独运行一组，完整评测需要先完成所有组。

`warp` 使用固定版本的上游 `xmimic/evaluate.py`。脚本校验源码 SHA-256 后，在实验目录创建临时副本，仅在主机端计算出每段归一化回报后保存数组。计算图、奖励、终止条件和原始源码均保持不变。

| 批次 | 检查点 | 每段副本 |
|---|---|---:|
| `folds` | 11 组留出模型和全量训练模型的第 600 轮 | 4 |
| `full` | 原始训练的第 50 至 600 轮，间隔 50 轮 | 4 |
| `repeat` | 同一份第 600 轮权重放入 12 个位置 | 4 |
| `solo` | 第 600 轮单独复载 | 4 或 1 |

`confirm` 另外启动 4 个独立进程，直接调用未修改的 `python -m xmimic.evaluate`，参数为 `--reps 4 --group 12`。每次都复用同一套权重，不改变训练种子。前面的 `full` 和这 4 次结果共同构成 5 批复测。

## mjlab 与 Isaac Lab

按需安装。请先阅读相应软件和 [NVIDIA Omniverse 许可](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html)。完整实验建议在基础项目以外预留 60 GB，实际占用取决于依赖缓存和留下的轨迹。依赖具体版本见 [pins](../scripts/validation/pins/)。

```bash
"$v" "$d" install mjgpu isaac mjenv paired
"$v" "$d" paired
"$v" "$d" mjlab-cpu
"$v" "$d" mjlab
"$v" "$d" physx
"$v" "$d" physx-gpu
"$v" "$d" placement
```

| 环境 | 用途 |
|---|---|
| `mjgpu` | mjlab 1.6.2、MuJoCo / MuJoCo Warp 3.11.0、PyTorch 2.11.0 + CUDA 12.8 |
| `isaac` | Isaac Lab 3.1.0 的 [OvPhysX 后端](https://isaac-sim.github.io/IsaacLab/develop/source/concepts/physics-backends/ovphysx.html)，直接加载内存中的 USD 场景，无需启动 Isaac Sim 桌面 |
| `mjenv` | mjlab 的 CPU 仿真子集和 PyTorch CPU 版，不含强化学习训练工具 |
| `paired` | PyTorch CPU 版配合 MuJoCo 3.17.0，和 JAX 共用原生步进器 |

`paired` 用相同的策略和步进器分别运行 MuJoCo 3.17 与 3.11。`mjlab-cpu` 和 `mjlab` 先验算观测、未来目标、身体特征和策略输出，再执行闭环。`physx` 导出 G1 刚体树、核对关键物理参数和 40 个姿态，随后在 CPU 上评测三个检查点。`physx-gpu` 复用同一导出模型，在 GPU 上对照三个检查点。`placement` 将同一个 `jumps1_subject2` 片段放在 40 个不同位置，单独检查场地布置对结果的影响。

### 两段起身动作的专项对照

上面的 `placement` 只覆盖跳跃片段。进行 [P6 对照](physx-isolation.md)时，需分别记录场景中实际加载的机器人数量和每步策略推理的行数。单环境条件只加载一个 G1。对照组在每步复制该机器人的反馈，取首行输出控制同一个 G1。直接创建 40 个机器人会同时改变物理场景和推理批量。

## 生成回放与本地报告

```bash
"$v" "$d" demo
"$v" "$d" score
"$v" "$d" report
echo "$d/report.html"
```

`demo` 使用 EGL 和 Mesa 软件渲染，依赖系统的 Mesa EGL 配置与 DejaVu Sans 字体。该步骤可选。默认生成冲刺受推、跳跃受推、低摩擦舞蹈的对照 GIF。存在 `paired` 和 `physx` 的完整结果时，还会生成地面翻滚的跨引擎回放。两侧均使用策略闭环产生的状态，用同一套 G1 外观渲染。达到终止条件后保留最后一帧并标记 `STOP`。

`score` 使用上游 JAX 奖励重新计算尚未评分的完整轨迹。`report` 检查状态、终止步、检查点摘要和各表口径，生成 `share/` 下的汇总表与图，并在实验目录生成 `report.html`。在浏览器中打开此文件即可按条件和动作名查找结果，无需启动服务。逐段比较默认选中第 250 轮与第 600 轮，可以单独更换对照条件。请将其与相邻的 `share/`、`media/` 目录一起保留。
