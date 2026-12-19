# π₀.₅ 的动作引导

在相同图像和机器人状态下，如果移除文字导致预测动作大幅分歧，降低额外外推的强度，能否减少过度修正，同时保留对目标物的指令响应？这里的分歧并不直接代表预测置信度。如果指令确实要求完全不同的轨迹，减弱引导反而可能降低成功率。

## 三个条件

[OpenPI 采样器](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py) 用同一组模型权重预测归一化动作块。记有语言条件的结果为 $C$，将词元 ID 和注意力掩码全部置零后的结果为 $U$。两次采样使用同一初始高斯噪声。在解归一化之前合并完整动作块，然后仅执行 OpenPI 输出变换一次。

| 服务模式 | 归一化输出 | 每次重规划的采样次数 |
|---|---|---:|
| `base` | $C$ | 1 |
| `fixed` | $U + s(C-U)$ | 2 |
| `adaptive` | $U + s_{eff}(C-U)$ | 2 |

`fixed` 对应 [VLA-CF 的 TF-CAG 参考实现](https://github.com/yuffish/VLA-CF/blob/8280a500a01f7f7d45efe202cb416ca362aa8c1a/openpi-cf/scripts/serve_policy_TF.py) 的默认 token 遮罩方式。选 $s=2$ 作为起点。没有训练或加载第二个视觉动作模型。仅在采样完成后融合，不干预 flow matching 的中间速度场。

`adaptive` 是本项目提出待验证的变体。对一个包含 $H$ 个时间步的动作块计算

$$
d = \sqrt{\frac{1}{7H}\sum_{t=1}^{H}\sum_{j=1}^{7}(C_{tj}-U_{tj})^2},
\qquad
s_{eff}=1+(s-1)\frac{\tau}{\tau+d}.
$$

- $d$ 只统计 LIBERO 使用的 7 个通道，含夹爪。其余填充通道不参与权重选择。
- $s\ge 1$，$\tau>0$。取 $s=2,\tau=0.25$ 起步，$d=0.25$ 时实际系数是 1.5，$d=1$ 时是 1.2。$\tau$ 的单位与归一化动作一致。
- 输出相对 $C$ 的额外修正 RMS 为 $(s-1)\tau d/(\tau+d)$，上界是 $(s-1)\tau$。这个界适用于整个动作块的均方根，不限制单个电机指令的峰值。
- 将 $s$ 设为 1 可以检查流水线一致性。固定和自适应仍执行两次采样，数值直接返回 $C$。

## 配对与资源约束

- 使用 [pi05_libero 配置](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L744-L750) 的 JAX 权重。该配置的 `discrete_state_input=False`，所以整个文本遮罩不会同时删掉编码在文本里的机器人状态。切换 OpenPI 版本需重新核对配置和私有采样接口。
- 每轮推理按 TF-CAG 的方式将 JAX 随机键拆分成四份，三种方法统一使用同一拆分顺序。WebSocket 服务为每个请求调用 `set_seed(sampling_seed)`，使配对方法在相同重规划序号获得同一份噪声。与原生 OpenPI 服务的默认拆分顺序有差异。
- 为比较延迟，每个服务建议仅运行一个客户端。单份模型、批量 1、两路串行，第一路动作传回主机后再运行第二路。估计容量时还需考虑 JAX 分配器和模拟器，实际 24 GB 显存峰值有待实测。
- `policy_timing.infer_ms` 包含服务内输入变换、两路或一路采样与同步、动作融合及输出变换。首个请求可能包含 JIT 编译。比较延迟前先预热，再重置种子。该指标不含离线 LLM、网络及环境执行时间。
- `policy_timing.guidance_scale` 是当前动作块实际系数，`action_gap_rms` 为 $d$。基线没有第二路采样，分歧值为 `None`。

先固定开发集和配对设置，调整 $\tau$ 后冻结参数。测试集建议同时看目标成功率、非目标成功率、目标接触率和延迟，报告失败与回退次数。低成本的补充对照是固定系数设为自适应方法在开发集上的平均系数，用于排除改善仅来自减小引导强度的可能。

## 校验

仓库根目录运行轻量单元测试，只需 Python 和 NumPy。安装了 JAX 时会额外使用真实的随机数和数组运算。单测中的策略后端是测试替身。

```bash
python -m unittest discover -s tests -p test_guidance.py -v
```

在已装好 OpenPI 的服务端环境中，以下代码会加载真实权重，用合成观测检查采样、输出形状和种子重置。它不评估机器人操作成功率。

```python
import numpy as np
from openpi.policies.libero_policy import make_libero_example
from pi_improve.guidance import build_policy

np.random.seed(7)
obs = make_libero_example()
obs["prompt"] = "put the bowl on the plate"
policy = build_policy("adaptive", 2.0, 7, "gs://openpi-assets/checkpoints/pi05_libero")
first = policy.infer(obs)
policy.set_seed(7)
replay = policy.infer(obs)
assert replay["actions"].shape == (10, 7)
np.testing.assert_allclose(first["actions"], replay["actions"], atol=1e-5)
print(replay["policy_timing"])
```
