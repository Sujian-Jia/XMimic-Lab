[← XMimic-Lab](../README.md)

# 自编动作对照

每张动图左侧是自编的参考动作，右侧是第 600 轮策略在 MuJoCo 中的闭环响应。两侧同步播放，方便对照手脚位置和动作节奏。以下七个动作独立于 LAFAN1 评测。

![屈膝转体抬臂](../assets/tracking.gif)

<table>
  <tr>
    <td align="center" width="50%"><a href="../assets/motions/stride.gif"><img src="../assets/motions/stride.gif" width="460" alt="向前迈步参考动作与策略响应"></a><br><strong>向前迈步</strong></td>
    <td align="center" width="50%"><a href="../assets/motions/step.gif"><img src="../assets/motions/step.gif" width="460" alt="交替抬膝参考动作与策略响应"></a><br><strong>交替抬膝</strong></td>
  </tr>
  <tr>
    <td align="center" width="50%"><a href="../assets/motions/punch.gif"><img src="../assets/motions/punch.gif" width="460" alt="转体出拳参考动作与策略响应"></a><br><strong>转体出拳</strong></td>
    <td align="center" width="50%"><a href="../assets/motions/bow.gif"><img src="../assets/motions/bow.gif" width="460" alt="俯身后摆臂参考动作与策略响应"></a><br><strong>俯身后摆臂</strong></td>
  </tr>
  <tr>
    <td align="center" width="50%"><a href="../assets/motions/sway.gif"><img src="../assets/motions/sway.gif" width="460" alt="左右侧屈展臂参考动作与策略响应"></a><br><strong>左右侧屈展臂</strong></td>
    <td align="center" width="50%"><a href="../assets/motions/press.gif"><img src="../assets/motions/press.gif" width="460" alt="蹲起上举参考动作与策略响应"></a><br><strong>蹲起上举</strong></td>
  </tr>
</table>

## 生成演示

完成 600 轮训练后，在支持 EGL 且安装 DejaVu Sans 字体的机器上运行：

```bash
./demo.sh
```

屈膝转体抬臂的动图保存在 `tmp/tracking.gif`。另外六段可以一次生成：

```bash
./scripts/gallery/run.sh
```

[动作生成脚本](../scripts/gallery/motions.py) 为每个动作生成 30 Hz 的参考序列。策略在 CPU 上以 50 Hz 闭环运行 6 秒，共 300 步。[渲染脚本](../scripts/gallery/draw.py) 检查终止标志后，将最后 3 秒以 25 帧/秒写入 `tmp/gallery/*.gif`。迈步时镜头分别跟随两侧机器人，抬膝时分别以各自的平均位置取景，画面用于比较姿态，不能据此判断绝对位移误差。

[`scripts/reference.py`](../scripts/reference.py) 生成屈膝、转体和抬臂参考动作，并用脚踝位置修正根节点高度。[`demo.sh`](../demo.sh) 在临时副本中为上游 CPU 示例补齐网络配置和速度先验，不修改上游源码。[`scripts/render.py`](../scripts/render.py) 将 6 秒轨迹的后 3 秒并排渲染为循环 GIF。
