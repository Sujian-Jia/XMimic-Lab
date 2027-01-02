# XMimic-Lab

在单张 RTX 3080 10 GB 上复现 [XMimic](https://github.com/nico-bohlinger/xmimic) 的 Unitree G1 全身动作跟踪。用 LAFAN1 的 40 段动作训练 600 轮，每 50 轮保存一次策略，再用 MuJoCo Warp 对全部 12 个检查点做闭环评测。官方代码之外，本仓库补充单卡配置、隔离安装、策略移植、跨引擎评测和渲染脚本。

**P1–P6 仿真复现已结项。** 对 40 段已训练动作做跨仿真器评测时，优先选用 **seed 3 的第 600 轮策略**，保留 seed 0 作为对照。在参加迁移测试的 seed 0、1、3 中，seed 3 在五个后端的回报均最高。五后端等权平均回报为 **0.856699**，完成率为 **99.0%**。其中 38/40 段在所有后端的全部副本中完成。

**单环境需要单独验收。** 在 PhysX GPU 上分别测试两段起身动作，保持各自原位和单个物理环境，seed 3 在单行推理时两段均失败。将同一反馈复制成 40 行推理、只用首行控制后，两段均通过。评测时应同时记录场地、并行环境和推理批量。结论限于仿真，未做实机测试。

[复现指南](docs/setup.md) · [P1–P6 实验结果](docs/replications.md) · [P6 单环境对照](docs/physx-isolation.md) · [初次训练结果](docs/results.md) · [跨平台与留出验证](docs/validation.md)

## 项目结论

重建环境后，seed 0 首次训练的五批回报均值为 0.848445。该策略与初次训练的权重不同，两次实验分开统计。

| 阶段 | 验证问题 | 主要结果 |
|---|---|---|
| P1 | 同一种子能否复现？ | seed 0 从头训练 5 次，导出策略一致。平均回报 0.848101，25 批均达到 0.82。 |
| P2 | 换种子后表现如何？ | 六个种子等权平均回报为 0.842414。每个种子的均值均达标，seed 5 只有 2/5 批达标。 |
| P3 | 策略能否跨仿真器迁移？ | seed 3 在原生 MuJoCo CPU、mjlab CPU 和 mjlab GPU 上均完成全部动作，在 PhysX CPU、GPU 上各完成 39/40 段。 |
| P4 | 固定条件下失败能否重现？ | PhysX 四组各重复 5 次，组内轨迹逐位一致。seed 3 在 CPU 和 GPU 上分别于 90.44 秒和 41.92 秒终止，两次涉及不同的起身动作。 |
| P5 | 换场地后排名会变吗？ | 两段起身动作等权，主扫描中 seed 3 在 CPU 的 32/40 个位置、GPU 的 37/40 个位置领先 seed 0。 |
| [P6](docs/physx-isolation.md) | 哪些设置会改变成败？ | 76 批对照显示，单环境下改变坐标或推理批量、并行时调整其他环境都可能改变成败。环境编号的独立影响仍无法确定。 |

按动作选择策略时还要看完成数。在 P6 的四点单环境测试和三种多环境同动作布局中，seed 0 在第二段起身动作 `fallAndGetUp2_subject3` 上的平均回报和完成数均更高。对未参与训练的动作，见[留出验证](docs/validation.md#留出验证)。

## 演示

初次训练第 600 轮策略在 MuJoCo 中的闭环响应。六个片段选自训练库，每段按原速播放 4 秒。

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

## 初次训练结果

下表使用上游四副本评测设置，12 个检查点同批运行，每个副本从 40 段动作的首帧开始跟踪。

| 训练轮数 | 平均归一化回报 | 平均失败段数 |
|---:|---:|---:|
| 250 | 0.702092 | 13.25 |
| 500 | 0.810584 | 3.00 |
| 550 | 0.801964 | 4.00 |
| 600 | 0.819479 | 3.25 |

第 600 轮平均回报最高，第 500 轮失败最少，从 250 轮到 600 轮每个副本平均少失败 10 段。原始整批评测距 0.82 还差 0.000521；固定同一批权重和评测设置另做 5 批复测后，第 600 轮均值为 0.822474，其中 3 批达到 0.82。逐轮曲线与各检查点的对比见 [docs/results.md](docs/results.md)。

## 初次训练的跨仿真器复测

固定第 600 轮权重，用同一批 40 段参考动作重新运行闭环。原生 MuJoCo 使用 JAX 策略，mjlab 和 Isaac Lab 使用移植后的 PyTorch 策略。

| 后端 | 每段副本 | 平均归一化回报 | 完成率 |
|---|---:|---:|---:|
| 原生 MuJoCo · CPU | 1 | 0.822653 | 92.5% |
| mjlab · MuJoCo Warp · GPU | 4 | 0.824860 | 93.1% |
| Isaac Lab · PhysX · CPU | 1 | 0.808128 | 90.0% |
| Isaac Lab · PhysX · GPU | 1 | 0.807794 | 90.0% |

泛化边界由留出实验给出：分别按受试者和动作类别移除训练数据、从头训练 11 个模型，回报从同批全量训练的 0.823096 降到 0.700924 和 0.667528，移除跌倒起身一类后 6 段全部提前终止。指令延迟、摩擦、外力推搡和观测噪声等 48 组扰动实验，以及各后端的误差分解，见 [docs/validation.md](docs/validation.md)；搭建复测环境的步骤见 [docs/validation-setup.md](docs/validation-setup.md)。上述实验固定训练种子 0，尚未做实机测试。

## 复现

按[复现指南](docs/setup.md)准备环境和数据。以下命令运行 seed 0 的 600 轮基线、整批评测和演示渲染。[阶段报告](docs/replications.md)和 [P6 实验设计](docs/physx-isolation.md)说明专项对照的设置与统计口径。本机调度脚本、原始实验记录、逐步轨迹和模型权重均不随仓库发布。

```bash
./lab train600 1024
run=$(cat runs/last-600)
./lab sweep "$run" 4 12
./scripts/lafan/run.sh
```

训练用 1,024 个并行环境、128 步回放缓存，世界模型和策略批量各 512。训练进程显存采样峰值 4,598 MiB，复用编译缓存时 600 轮耗时 59.38 秒。

## 来源与许可

训练算法和评测器来自 Nico Bohlinger 与 Jan Peters 的 XMimic，本仓库固定在提交 [63858b8](https://github.com/nico-bohlinger/xmimic/tree/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb)。动作数据来自 Ubisoft La Forge 的 [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)，适用 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)；动图仅作非商业研究展示，数据、网格和权重不随仓库发布。
