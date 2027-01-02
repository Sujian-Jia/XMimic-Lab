[← XMimic-Lab](../README.md)

# 复现指南

在仓库根目录执行下列命令。使用数据前请阅读[数据与许可](#数据与许可)。

## 环境要求

- Linux x86_64
- NVIDIA GPU 和可用驱动
- Bash、curl、Git、tar、gzip、unzip 及常用 GNU 工具
- 至少 20 GB 可用空间

实验机配置为 Ubuntu 22.04、RTX 3080 10 GB、NVIDIA 驱动 580.196.07。安装过程会从 GitHub、PyPI、conda-forge 和 Hugging Face 下载依赖与数据。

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

训练依赖版本见 [train-pins.txt](../configs/train-pins.txt)，评测依赖版本见 [eval-pins.txt](../configs/eval-pins.txt)。首次单轮检查的 AOT 编译耗时 153.4 秒；600 轮的 59.38 秒包含缓存加载与保存，不含首次编译。脚本已移除实验机专用路径，但尚未在第二台机器上完成全新安装验证。

## 训练与评测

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

完成训练后可以[生成首页的六段仿真](motions.md)。

完整的跨仿真器复测需要额外环境。请先完成上述 600 轮训练，再按[复测步骤](validation-setup.md)建立独立目录。

以上命令覆盖 seed 0 基线。重建环境后的 [P1–P6 实验](replications.md)另行组织重复训练和迁移评测。本仓库提供 [P6 对照协议与汇总结果](physx-isolation.md)，未包含本机专项调度脚本、实验权重和原始轨迹。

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

### 常用命令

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
