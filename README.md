# XMimic-Lab

在单张 RTX 3080 10 GB 上复现 [XMimic](https://github.com/nico-bohlinger/xmimic) 的人形机器人运动跟踪实验，并比较不同训练轮数的策略。

本仓库基于上游提交 [`63858b8`](https://github.com/nico-bohlinger/xmimic/tree/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb)，主要补充单卡配置、环境隔离、资源监控、检查点评测和演示渲染脚本。训练算法与官方评测器来自 Nico Bohlinger 和 Jan Peters 的论文 [XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute](https://nico-bohlinger.github.io/papers/2026_xmimic_xsoma.pdf)。

## 动作跟踪

每张动图左侧是自编的参考动作，右侧是第 600 轮策略在 MuJoCo 中的闭环响应。两侧同步播放，方便对照手脚位置和动作节奏。以下七个动作独立于 LAFAN1 评测。

![屈膝转体抬臂](assets/tracking.gif)

<table>
  <tr>
    <td align="center" width="50%"><a href="assets/motions/stride.gif"><img src="assets/motions/stride.gif" width="460" alt="向前迈步参考动作与策略响应"></a><br><strong>向前迈步</strong></td>
    <td align="center" width="50%"><a href="assets/motions/step.gif"><img src="assets/motions/step.gif" width="460" alt="交替抬膝参考动作与策略响应"></a><br><strong>交替抬膝</strong></td>
  </tr>
  <tr>
    <td align="center" width="50%"><a href="assets/motions/punch.gif"><img src="assets/motions/punch.gif" width="460" alt="转体出拳参考动作与策略响应"></a><br><strong>转体出拳</strong></td>
    <td align="center" width="50%"><a href="assets/motions/bow.gif"><img src="assets/motions/bow.gif" width="460" alt="俯身后摆臂参考动作与策略响应"></a><br><strong>俯身后摆臂</strong></td>
  </tr>
  <tr>
    <td align="center" width="50%"><a href="assets/motions/sway.gif"><img src="assets/motions/sway.gif" width="460" alt="左右侧屈展臂参考动作与策略响应"></a><br><strong>左右侧屈展臂</strong></td>
    <td align="center" width="50%"><a href="assets/motions/press.gif"><img src="assets/motions/press.gif" width="460" alt="蹲起上举参考动作与策略响应"></a><br><strong>蹲起上举</strong></td>
  </tr>
</table>

## 实验结果

将上游单卡预设的并行环境数、回放缓存和训练批量缩小后，从头训练 250 轮和 600 轮，并对 12 个检查点做闭环评测。

实验环境为 1,024 个并行环境。600 轮训练的进程显存峰值为 4,598 MiB，耗时为 59.38 秒（已命中编译缓存，不含首次编译）。评测使用 4 个副本，每个副本 40 段动作。

| 检查点 | 平均归一化回报 ↑ | 按帧加权回报 ↑ | 平均失败段数 ↓ |
|---:|---:|---:|---:|
| 250 | 0.702092 | 0.721158 | 13.25 |
| 500 | 0.810584 | 0.825340 | **3.00** |
| 550 | 0.801964 | 0.819826 | 4.00 |
| 600 | **0.819479** | **0.836313** | 3.25 |

按平均归一化回报选择第 600 轮，按失败段数选择第 500 轮。第 600 轮相比第 250 轮，平均回报提高 0.117387，每个副本平均少失败 10 段。

单独复测第 600 轮时达到 0.821722；上游四副本整批评测为 0.819479，尚未达到 0.82。达标判断应使用每段等权的 `norm_return`，不能使用按帧加权回报。

![各检查点的平均归一化回报与失败段数](results/returns.svg)

不同评测分组的结果如下：

| 评测方式 | 250 轮 | 600 轮 |
|---|---:|---:|
| 4 副本，12 个检查点同批 | 0.702092 | 0.819479 |
| 4 副本，每组 6 个检查点 | 0.710888 | 0.815727 |
| 1 副本，12 个检查点同批 | 0.712966 | 0.821384 |
| 1 副本，各自独立复载 | 0.691812 | 0.821722 |

最后一行比较两次训练的末轮，失败段数从 14 段减少到 3 段。两次训练第 250 轮的策略参数和归一化数组逐项一致；评测分组造成的波动尚未定位原因。完整数据见 [metrics.csv](results/metrics.csv)。

实验固定种子 0，结果只覆盖仿真中的这 40 段动作，不代表跨种子、未见动作或实机表现。

## 复现

### 环境要求

- Linux x86_64
- NVIDIA GPU 和可用驱动
- Bash、curl、Git、tar、gzip、unzip 及常用 GNU 工具
- 至少 20 GB 可用空间

实验机配置为 Ubuntu 22.04、RTX 3080 10 GB、NVIDIA 驱动 580.196.07。安装过程会从 GitHub、PyPI、conda-forge 和 Hugging Face 下载依赖与数据，请先阅读[数据与许可](#数据与许可)。

```bash
git clone https://github.com/Sujian-Jia/XMimic-Lab.git
cd XMimic-Lab
env -i PATH=/usr/bin:/bin /bin/bash --noprofile --norc scripts/bootstrap.sh
./lab smoke 1024
```

脚本将环境、缓存和下载内容放在仓库内的独立目录，并关闭 JAX 显存预分配。检测到其他 GPU 计算进程时，训练和评测会退出。

| 阶段 | 环境 | 校验内容 |
|---|---|---|
| 数据准备 | `scripts/fetch.sh` 与上游工具 | 40 个 CSV、35 个网格的 SHA-256，共 441,140 帧、29 个关节 |
| 训练 | Python 3.12、JAX 0.7.2、NablaEngine 1.0.5、nvcc 12.8 | GPU 计算、原生 FFI 算子、单轮训练 |
| 评测 | Python 3.11、JAX 0.7.2、MuJoCo Warp 3.17.0 | 权重摘要、内部轮号、评测段数和返回值 |

训练依赖版本见 [train-pins.txt](configs/train-pins.txt)，评测依赖版本见 [eval-pins.txt](configs/eval-pins.txt)。首次单轮检查的 AOT 编译耗时 153.4 秒；上述 59.38 秒包含缓存加载与保存，不含首次编译。脚本已移除实验机专用路径，但尚未在第二台机器上完成全新安装验证。

### 训练与评测

```bash
./lab train600 1024
run=$(cat runs/last-600)
./lab sweep "$run" 4 12
./lab eval "$run" 600
```

训练使用 `lafan1`、种子 0、128 步回放缓存，世界模型和策略批量均为 512。第 200 轮后，预测长度从 32 步增加到 64 步；每 50 轮保存一次检查点。评测从每段首帧开始，关闭动作延迟。每次运行都会创建新目录。

`sweep` 会评测第 50 至 600 轮的检查点，后两个参数分别为每段副本数和每批检查点数。`eval` 用于单独复测指定检查点。

运行目录中主要文件：

| 文件 | 内容 |
|---|---|
| `weights.sha256` | 检查点权重校验值 |
| `gpu.csv`、`measure.json` | 显存采样、耗时和退出码 |
| `eval_jax_r4.csv` | 各检查点回报与失败段名 |
| `ranking.txt`、`best.npz` | 回报排名和最高分权重的本地链接 |

复现 250 轮基线：

```bash
./lab train 1024
baseline=$(cat runs/last-train)
./lab check "$baseline"
./lab eval "$baseline"
```

`check` 会核对损失、预测长度切换，以及第 50、250 轮的同名策略参数。导出的文件只包含策略与归一化器，不能完整恢复优化器和世界模型。

## 生成演示

完成 600 轮训练后，在支持 EGL 且安装 DejaVu Sans 字体的机器上运行：

```bash
./demo.sh
```

屈膝转体抬臂的动图保存在 `tmp/tracking.gif`。另外六段可以一次生成：

```bash
./scripts/gallery/run.sh
```

[动作生成脚本](scripts/gallery/motions.py) 为每个动作生成 30 Hz 的参考序列。策略在 CPU 上以 50 Hz 闭环运行 6 秒，共 300 步。[渲染脚本](scripts/gallery/draw.py) 检查终止标志后，将最后 3 秒以 25 帧/秒写入 `tmp/gallery/*.gif`。迈步时镜头分别跟随两侧机器人，抬膝时分别以各自的平均位置取景，画面用于比较姿态，不能据此判断绝对位移误差。

[`scripts/reference.py`](scripts/reference.py) 生成屈膝、转体和抬臂参考动作，并用脚踝位置修正根节点高度。[`demo.sh`](demo.sh) 在临时副本中为上游 CPU 示例补齐网络配置和速度先验，不修改上游源码。[`scripts/render.py`](scripts/render.py) 将 6 秒轨迹的后 3 秒并排渲染为循环 GIF。

## 目录说明

```text
.
├── lab                  # 训练与评测入口
├── demo.sh              # 演示入口
├── scripts/             # 安装、训练、评测与渲染脚本
├── configs/             # 依赖版本和下载校验文件
├── results/             # 评测数据与图表
├── assets/              # README 演示图片
└── README.md
```

常用命令：

```bash
./lab deps              # 安装 Python 依赖
./lab fetch             # 下载动作和网格数据
./lab pack              # 打包 LAFAN1 数据
./lab build             # 编译原生算子
./lab probe             # 检查 GPU 与 FFI 环境
./lab smoke 1024        # 单轮训练检查
./lab train 1024        # 训练 250 轮
./lab train600 1024     # 训练 600 轮
./lab check RUN_DIR     # 检查训练结果
./lab eval RUN_DIR ITER # 单独评测检查点
./lab sweep RUN_DIR REPS GROUP_SIZE
```

## 数据与许可

本仓库不分发上游源代码、模型权重、动作文件、网格或原始日志。安装脚本会下载固定提交的上游代码，动作和网格数据需要单独获取。

上游代码采用 [MIT 许可](https://github.com/nico-bohlinger/xmimic/blob/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb/LICENSE)，第三方材料适用[各自条款](https://github.com/nico-bohlinger/xmimic/blob/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb/THIRD_PARTY_NOTICES.md)。

动作数据来自 Ubisoft La Forge 的 LAFAN1，见 Harvey 等人的《Robust Motion In-betweening》及 [G1 重定向数据源](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)。动作数据适用 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)，上游声明 LAFAN1 训练权重仅限非商业使用。Unitree G1 描述采用 BSD-3-Clause。
