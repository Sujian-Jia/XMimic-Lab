<div align="center">

# XMimic · G1 Motion Tracking

**在一张 10 GB 的 RTX 3080 上训练人形机器人，如何选出最好的策略？**

[![Upstream](https://img.shields.io/badge/XMimic-63858b8-172843?style=flat-square)](https://github.com/nico-bohlinger/xmimic/tree/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb)
![GPU](https://img.shields.io/badge/RTX_3080-10_GB-477534?style=flat-square)
![JAX](https://img.shields.io/badge/JAX-0.7.2-5b52a3?style=flat-square)
![MuJoCo](https://img.shields.io/badge/MuJoCo_Warp-3.17.0-00796b?style=flat-square)

[实验结果](#实验结果) · [复现步骤](#复现步骤) · [生成动图](#生成动图) · [逐轮数据](metrics.csv) · [来源与许可](#来源与许可)

<img src="tracking.gif" width="960" alt="左侧是自编屈膝抬臂参考动作，右侧是第 600 轮策略驱动 G1 在 MuJoCo 中闭环跟踪的响应">

<sub>左侧为程序生成的参考动作，右侧为第 600 轮策略的 MuJoCo 闭环响应。两侧共用时间轴与相机。该演示独立于下方 LAFAN1 评测。</sub>

</div>

## 实验结果

我在 [XMimic](https://github.com/nico-bohlinger/xmimic) 的单卡预设上缩小了并行环境数、回放缓存和训练批量，分别从头训练 250 轮和 600 轮。为了判断多训练 350 轮带来了什么变化，我对 12 个检查点逐一做了闭环评测，并把得分最高的权重单独加载复测。

| 训练规模 | 进程显存峰值 | 600 轮进程耗时 | 评测规模 |
|:---:|:---:|:---:|:---:|
| 1,024 个环境 | 4,598 MiB | 59.38 秒，命中编译缓存 | 12 个检查点 × 40 段 × 4 副本 |

**按平均归一化回报选第 600 轮，按失败段数选第 500 轮。** 在同一批四副本评测里，第 600 轮比第 250 轮的平均回报提高了 0.117387，每个副本平均少失败 10 段。第 500 轮虽然回报略低，但失败段数最少。

| 检查点 | 平均归一化回报 ↑ | 按帧加权回报 ↑ | 平均失败段数 ↓ |
|---:|---:|---:|---:|
| 250 | 0.702092 | 0.721158 | 13.25 |
| 500 | 0.810584 | 0.825340 | **3.00** |
| 550 | 0.801964 | 0.819826 | 4.00 |
| 600 | **0.819479** | **0.836313** | 3.25 |

![四副本整批评测下各检查点的平均归一化回报与失败段数](returns.svg)

### 到底有没有达到 0.82？

**单独复测达到了。按上游四副本整批评测，还差 0.000521。** 上游用每段等权的 `norm_return` 判断是否过线。先对每段累计奖励按理论最大值归一化，再对片段和副本求平均。按帧加权会让长片段占更大比重，因此不能拿 0.836313 直接判定达标。

<details>
<summary><strong>展开对照实验</strong> · 相同权重在不同仿真批量下的结果</summary>

| 评测方式 | 250 轮 | 600 轮 |
|---|---:|---:|
| 4 副本，12 个检查点同批 | 0.702092 | 0.819479 |
| 4 副本，每组 6 个检查点 | 0.710888 | 0.815727 |
| 1 副本，12 个检查点同批 | 0.712966 | 0.821384 |
| 1 副本，各自独立复载 | 0.691812 | 0.821722 |

最后一行比较两次训练的末轮，失败从 14 段减少到 3 段，剩下的都是跌倒起身动作。两次训练第 250 轮的 20 个策略参数数组和 6 个归一化数组逐项一致。前三行使用同一次 600 轮训练的权重。不同分组结果有波动，具体成因尚未隔离。

上游每批最多评测 24 个检查点，本实验的 12 个可以一次评完。四副本的失败段数是四次计数的平均值，因此会出现小数。[metrics.csv](metrics.csv) 中的 r1 和 r4 均为 12 个检查点同批的结果。

</details>

> [!NOTE]
> 实验固定种子 0，使用同一动作库训练和选权重。四个副本共用策略。结果仅覆盖仿真中的这 40 段动作，尚未验证跨种子稳定性、未见动作或实机表现。

## 复现步骤

### 1. 准备环境

实验机为 Ubuntu 22.04、RTX 3080 10 GB、NVIDIA 驱动 580.196.07。需要 Linux x86_64、可用的 NVIDIA 驱动、Bash、curl、Git、tar、gzip、unzip 和常用 GNU 工具。建议预留至少 20 GB 空间。先阅读[数据条款](#来源与许可)，安装脚本将从 GitHub、PyPI、conda-forge 和 Hugging Face 下载依赖与数据。

```bash
git clone https://github.com/Sujian-Jia/xmimic-rtx3080-repro.git
cd xmimic-rtx3080-repro
env -i PATH=/usr/bin:/bin /bin/bash --noprofile --norc bootstrap.sh
./lab smoke 1024
```

| 阶段 | 工具 | 校验 |
|---|---|---|
| 数据准备 | [fetch.sh](fetch.sh) 与上游打包程序 | 40 个 CSV、35 个网格的 SHA-256，441,140 帧、29 个关节 |
| 训练 | [Python 3.12](train-pins.txt)、JAX 0.7.2、NablaEngine 1.0.5、nvcc 12.8 | GPU 矩阵计算、原生 FFI 算子、单轮训练 |
| 评测 | [Python 3.11](eval-pins.txt)、JAX 0.7.2、MuJoCo Warp 3.17.0 | 权重摘要、内部轮号、评测段数和返回值 |

启动器将环境和缓存放在本项目内，关闭 JAX 显存预分配。检测到已有 GPU 计算进程时会退出。初次单轮检查的 AOT 编译耗时 153.4 秒。表中的 59.38 秒包含缓存加载与保存，未计首次编译。显存每约 0.5 秒采样一次，训练时整卡峰值为 6,909 MiB。公开脚本已去掉实验机专用路径，尚未在第二台机器全新安装验证。

### 2. 从头训练并评测全部检查点

```bash
./lab train600 1024
run=$(cat runs/last-600)
./lab sweep "$run" 4 12
./lab eval "$run" 600
```

训练采用 `lafan1`，回放缓存 128 步，世界模型和策略批量各 512。第 200 轮后预测长度由 32 步增至 64 步，每 50 轮保存一次策略。评测从每段首帧开始，关闭动作延迟。每次执行都创建新目录。

| 文件 | 用途 |
|---|---|
| `weights.sha256` | 检查训练目录内的权重是否改变 |
| `gpu.csv`、`measure.json` | 查看整卡与进程显存、耗时和退出码 |
| `eval_jax_r4.csv` | 查看各检查点回报与失败段名 |
| `ranking.txt`、`best.npz` | 查看回报排名与指向最高分权重的本地链接 |

<details>
<summary>复现 250 轮基线和分组对照</summary>

```bash
./lab train 1024
baseline=$(cat runs/last-train)
./lab check "$baseline"
./lab eval "$baseline"

run=$(cat runs/last-600)
./lab sweep "$run" 1 12
./lab sweep "$run" 4 6
```

`sweep` 最后两个参数分别是每段副本数和每批检查点数。`check` 核对基线损失与预测长度切换，并比较第 50、250 轮的同名策略参数。导出文件包含平均策略与归一化器，不能用于完整恢复优化器和世界模型。

</details>

## 生成动图

完成 600 轮训练后，在支持 EGL 的机器上执行以下命令。需要系统提供 DejaVu Sans 字体。

```bash
./demo.sh
# 输出 tmp/tracking.gif
```

[reference.py](reference.py) 生成屈膝、转体和抬臂目标，用脚踝位置修正根节点高度。[demo.sh](demo.sh) 在临时副本中为上游 CPU 示例补上与评测器一致的网络配置和速度先验。策略每秒读取 50 次仿真状态并输出动作，MuJoCo 积分得到下一步姿态。[render.py](render.py) 并排渲染 6 秒轨迹的后 3 秒，循环播放。演示只使用自编参考动作，未使用 LAFAN1 片段作展示素材。

## 来源与许可

本仓库的工作包括单卡配置、环境隔离、资源采样、检查点排序、评测对照和演示制作。使用 Codex 辅助编写脚本、排错和运行实验。训练算法和官方评测器来自 Nico Bohlinger 与 Jan Peters 的 [XMimic and XSoma](https://github.com/nico-bohlinger/xmimic#citation)，固定提交 [63858b8](https://github.com/nico-bohlinger/xmimic/tree/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb)。

上游代码采用 [MIT 许可](https://github.com/nico-bohlinger/xmimic/blob/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb/LICENSE)，第三方材料适用[各自条款](https://github.com/nico-bohlinger/xmimic/blob/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb/THIRD_PARTY_NOTICES.md)。

动作来源为 Ubisoft La Forge 的 LAFAN1，见 Harvey 等人的《Robust Motion In-betweening》及 [G1 重定向数据源](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)。动作数据适用 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)，上游声明 LAFAN1 训练权重仅限非商业使用。Unitree G1 描述采用 BSD-3-Clause。本仓库不分发上游源代码、模型权重、动作文件、网格、上游演示 GIF 或原始日志。
