# Sources

The inference, observation, reference-motion and scoring code follows [XMimic](https://github.com/nico-bohlinger/xmimic/tree/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb) by Nico Bohlinger. The local scripts implement a PyTorch port of the frozen actor, use the original reward and termination functions, and export the G1 model to USD on the user's machine. The upstream MIT notice is reproduced below.

The following projects provide the simulation runtimes.

- [MuJoCo](https://github.com/google-deepmind/mujoco) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)
- [mjlab](https://github.com/mujocolab/mjlab)
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and [OvPhysX](https://isaac-sim.github.io/IsaacLab/develop/source/concepts/physics-backends/ovphysx.html)

The dependency lists refer to third-party distributions. The upstream MIT notice does not change their licensing terms. The data and G1 assets have separate [credits and usage terms](../../docs/setup.md#数据与许可). See also [XMimic third-party notices](https://github.com/nico-bohlinger/xmimic/blob/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb/THIRD_PARTY_NOTICES.md).

## Upstream license

MIT License

Copyright (c) 2026 Nico Bohlinger

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
