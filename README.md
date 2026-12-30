# XMimic-Lab

在单张 **RTX 3080 10 GB** 上复现 [XMimic](https://github.com/nico-bohlinger/xmimic) 的 Unitree G1 全身动作跟踪。用 LAFAN1 的 40 段动作训练 600 轮，每 50 轮保存一次策略，再用 MuJoCo Warp 闭环评测全部 12 个检查点。

[复现指南](docs/setup.md) · [评测记录](docs/results.md) · [动作与渲染](docs/motions.md) · [逐轮数据](results/metrics.csv)

## G1 动作跟踪

下方是第 600 轮策略在 MuJoCo 中的闭环响应。六个片段选自训练库，每段按原速播放 4 秒。点击动图可放大。

<table>
  <tr>
    <td align="center" width="50%"><a href="assets/lafan/sprint.gif"><img src="assets/lafan/sprint.gif" width="420" alt="G1 俯身起跑后加速冲刺"></a><br><strong>俯身起跑</strong></td>
    <td align="center" width="50%"><a href="assets/lafan/jump.gif"><img src="assets/lafan/jump.gif" width="420" alt="G1 助跑后腾空转身落地"></a><br><strong>跳跃转身</strong></td>
  </tr>
  <tr>
    <td align="center"><a href="assets/lafan/dance.gif"><img src="assets/lafan/dance.gif" width="420" alt="G1 舞蹈中的翻转和低姿落地"></a><br><strong>舞蹈 · 翻转落地</strong></td>
    <td align="center"><a href="assets/lafan/kick.gif"><img src="assets/lafan/kick.gif" width="420" alt="G1 起跳后向前踢腿"></a><br><strong>格斗 · 腾空踢腿</strong></td>
  </tr>
  <tr>
    <td align="center"><a href="assets/lafan/dance2.gif"><img src="assets/lafan/dance2.gif" width="420" alt="G1 展臂跳步后下蹲"></a><br><strong>舞蹈 · 展臂跳步</strong></td>
    <td align="center"><a href="assets/lafan/fight.gif"><img src="assets/lafan/fight.gif" width="420" alt="G1 格斗步法与转身出拳"></a><br><strong>格斗 · 移步出拳</strong></td>
  </tr>
</table>

[片段出处与时间点](docs/motions.md) · [参考动作与策略响应对照](docs/synthetic.md)

## 训练与评测

**第 600 轮平均回报最高，第 500 轮失败最少。** 从第 250 轮到第 600 轮，每个副本平均少失败 10 段。下表使用上游四副本评测设置，12 个检查点同批运行，每个副本从 40 段动作的首帧开始跟踪。

| 训练轮数 | 平均归一化回报 ↑ | 平均失败段数 ↓ |
|---:|---:|---:|
| 250 | 0.702092 | 13.25 |
| 500 | 0.810584 | **3.00** |
| 550 | 0.801964 | 4.00 |
| 600 | **0.819479** | 3.25 |

第 600 轮单独复测得到 0.821722，但四副本整批结果距离 0.82 还差 0.000521。实验使用种子 0，训练与评测共用动作库，尚未测试未见动作或实机表现。[查看曲线与分组对照](docs/results.md)

## 在单卡上复现

训练采用 1,024 个并行环境、128 步回放缓存，世界模型和策略批量均为 512。训练进程显存采样峰值为 **4,598 MiB**。复用编译缓存时，600 轮进程耗时 **59.38 秒**。

按[安装步骤](docs/setup.md)准备好环境和数据后，在仓库根目录运行：

```bash
./lab train600 1024
run=$(cat runs/last-600)
./lab sweep "$run" 4 12
./scripts/lafan/run.sh
```

## 来源与许可

训练算法和评测器来自 Nico Bohlinger 与 Jan Peters 的 [XMimic and XSoma](https://nico-bohlinger.github.io/papers/2026_xmimic_xsoma.pdf)，固定在 [63858b8](https://github.com/nico-bohlinger/xmimic/tree/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb)。本仓库补充单卡配置、隔离安装、资源采样、检查点比较和仿真渲染脚本。

动作来源为 Ubisoft La Forge 的 [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)，适用 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)。动图仅作非商业研究展示。数据、网格和权重不随仓库发布。[完整署名与使用条款](docs/setup.md#数据与许可)
