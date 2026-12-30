[← XMimic-Lab](../README.md)

# 六段闭环仿真

从训练库中按移动距离、脚踝高度、四肢速度和躯干高度变化筛选候选片段，再检查实际仿真的起跳、落地和跟踪情况。六段都使用同一个第 600 轮策略。起始时间以各自原始片段开头为零点。

| 演示 | 参考片段 | 初始化时间 | 展示区间（秒） |
|---|---|---:|---:|
| [俯身起跑](../assets/lafan/sprint.gif) | `sprint1_subject4` | 199.0 | 199.6–203.6 |
| [跳跃转身](../assets/lafan/jump.gif) | `jumps1_subject1` | 221.8 | 222.4–226.4 |
| [翻转落地](../assets/lafan/dance.gif) | `dance1_subject1` | 103.8 | 104.4–108.4 |
| [腾空踢腿](../assets/lafan/kick.gif) | `fightAndSports1_subject4` | 27.0 | 27.6–31.6 |
| [展臂跳步](../assets/lafan/dance2.gif) | `dance1_subject2` | 68.6 | 69.2–73.2 |
| [移步出拳](../assets/lafan/fight.gif) | `fight1_subject2` | 220.6 | 221.2–225.2 |

## 生成方法

完成[环境配置和 600 轮训练](setup.md)后，在支持 EGL 的机器上执行：

```bash
./scripts/lafan/run.sh
```

[运行脚本](../scripts/lafan/run.sh) 校验权重和数据，在上游 CPU 示例的临时副本中补上网络配置与速度先验。每段从指定帧的状态初始化，以 50 Hz 运行 5 秒，策略根据机器人状态和参考目标输出控制动作。六段在本次运行中均完成 250 个控制步，未触发提前终止。

[渲染脚本](../scripts/lafan/render.py) 只读取策略驱动的 MuJoCo 状态，取第 30 至 228 步，每隔两步采样一次。镜头平滑跟随水平移动，保留真实的垂直起伏。每张 GIF 为 480 × 320、25 帧/秒，保存在 `tmp/showcase/`。

这些是选段演示。正式[评测](results.md)在 MuJoCo Warp 中从每段首帧开始，覆盖全部 40 段。

## 数据来源

Ubisoft La Forge，F. G. Harvey、M. Yurick、D. Nowrouzezahrai 和 C. Pal，*Robust Motion In-betweening*，2020。[LAFAN1 原始项目](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) · [G1 重定向数据](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) · [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)。

仅用于非商业研究展示。仓库不提供源动作、参考轨迹、模型权重或机器人网格。另见 [XMimic 第三方声明](https://github.com/nico-bohlinger/xmimic/blob/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb/THIRD_PARTY_NOTICES.md)。
