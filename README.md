# XMimic-Lab

在单张 RTX 3080 10 GB 上复现 [XMimic](https://github.com/nico-bohlinger/xmimic) 的 Unitree G1 全身动作跟踪。用 LAFAN1 的 40 段动作训练 600 轮，每 50 轮保存一次策略，再用 MuJoCo Warp 对全部 12 个检查点做闭环评测。官方代码之外，本仓库补充单卡配置、隔离安装、策略移植、跨引擎评测和渲染脚本。

## 演示

第 600 轮策略在 MuJoCo 中的闭环响应。六个片段选自训练库，每段按原速播放 4 秒。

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

片段出处与时间点整理在 [docs/motions.md](docs/motions.md)。

## 结果

下表使用上游四副本评测设置，12 个检查点同批运行，每个副本从 40 段动作的首帧开始跟踪。

| 训练轮数 | 平均归一化回报 | 平均失败段数 |
|---:|---:|---:|
| 250 | 0.702092 | 13.25 |
| 500 | 0.810584 | 3.00 |
| 550 | 0.801964 | 4.00 |
| 600 | 0.819479 | 3.25 |

第 600 轮平均回报最高，第 500 轮失败最少，从 250 轮到 600 轮每个副本平均少失败 10 段。原始整批评测距 0.82 还差 0.000521；固定同一批权重和评测设置另做 5 批复测后，第 600 轮均值为 0.822474，其中 3 批达到 0.82。逐轮曲线与各检查点的对比见 [docs/results.md](docs/results.md)。

## 跨仿真器复测

固定第 600 轮权重，用同一批 40 段参考动作重新运行闭环。原生 MuJoCo 使用 JAX 策略，mjlab 和 Isaac Lab 使用移植后的 PyTorch 策略。

| 后端 | 每段副本 | 平均归一化回报 | 完成率 |
|---|---:|---:|---:|
| 原生 MuJoCo · CPU | 1 | 0.822653 | 92.5% |
| mjlab · MuJoCo Warp · GPU | 4 | 0.824860 | 93.1% |
| Isaac Lab · PhysX · CPU | 1 | 0.808128 | 90.0% |
| Isaac Lab · PhysX · GPU | 1 | 0.807794 | 90.0% |

泛化边界由留出实验给出：分别按受试者和动作类别移除训练数据、从头训练 11 个模型，回报从同批全量训练的 0.823096 降到 0.700924 和 0.667528，移除跌倒起身一类后 6 段全部提前终止。指令延迟、摩擦、外力推搡和观测噪声等 48 组扰动实验，以及各后端的误差分解，见 [docs/validation.md](docs/validation.md)；搭建复测环境的步骤见 [docs/validation-setup.md](docs/validation-setup.md)。上述实验固定训练种子 0，尚未做实机测试。

## 重复与迁移实验

种子 0 五次从头训练的末轮均值为 0.848101，种子 1 至 5 为 0.820344 至 0.861242，六种子等权均值 0.842414。种子 0、1、3 在五个后端上的 15 组迁移评测中，mjlab 与原生 MuJoCo 差距不超过 0.0052，PhysX 低 0.0097 至 0.0302。PhysX 上固定输入独立重复五个进程时，四组结果逐位一致。数据、表格和两段起身动作的高度误差曲线见 [docs/replications.md](docs/replications.md)。

## 复现

按 [docs/setup.md](docs/setup.md) 完成环境和数据准备后，在仓库根目录依次运行：

```bash
./lab train600 1024
run=$(cat runs/last-600)
./lab sweep "$run" 4 12
./scripts/lafan/run.sh
```

训练用 1,024 个并行环境、128 步回放缓存，世界模型和策略批量各 512。训练进程显存采样峰值 4,598 MiB，复用编译缓存时 600 轮耗时 59.38 秒。

## 来源与许可

训练算法和评测器来自 Nico Bohlinger 与 Jan Peters 的 XMimic，本仓库固定在提交 [63858b8](https://github.com/nico-bohlinger/xmimic/tree/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb)。动作数据来自 Ubisoft La Forge 的 [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)，适用 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)；动图仅作非商业研究展示，数据、网格和权重不随仓库发布。
