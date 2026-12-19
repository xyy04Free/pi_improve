# 已完成的验证

## 本地 0.5B 语言实验

在 Windows、RTX 3050 Laptop 4 GB、Python 3.12、PyTorch 2.7.1+cu118、Transformers 4.57.3、PEFT 0.17.1 上使用 [Qwen2.5-0.5B-Instruct 固定版本](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)。两组都使用同一份双语结构化提示和贪心解码，只有第二组加载 LoRA。先前根据开发集中两条指令修改过提示，详见[语言实验](language.md)。未按测试结果调参。

训练只读取 126 条 train 样本，随机种子 42，秩 8，微批 1，累积 8，学习率 0.0001，三轮共 48 次参数更新，540,672 个可训练参数。每轮按样本平均的训练损失为 0.29209、0.17604、0.11419。PyTorch 记录的训练张量分配峰值为 1,869,314,048 字节，约 1.74 GiB，不含驱动和缓存。适配器文件 SHA-256 为 `13318f3d17292522e8fc46d138d8761d731a033f7550ca73440bb49b0f0da0d4`。仓库仅保存复现方法和预测记录，权重未上传。

| 样本 | 原模型五字段全匹配 | LoRA 五字段全匹配 | 原模型格式回退 | LoRA 格式回退 |
|---|---:|---:|---:|---:|
| 开发集 | 0/18 | 4/18 | 15/18 | 4/18 |
| 测试集 | 1/27 | 18/27 | 16/27 | 0/27 |
| 测试集原始英文 | 0/3 | 3/3 | 2/3 | 0/3 |
| 测试集英文改写 | 1/12 | 9/12 | 7/12 | 0/12 |
| 测试集中文改写 | 0/12 | 6/12 | 7/12 | 0/12 |

**测试集只含三个独立任务。** 各任务的九种说法共享金标。LoRA 在 g08、s06、o07 各匹配 6/9、3/9、9/9。开发集的柜顶场景 g02 为 0/9。不能把 27 条指令视作 27 个独立场景，也不能用槽位匹配推断机械臂成功率。两组推理任务在同一块显卡上有重叠，缓存中的耗时仅用于诊断。

### 值得复核的三种错误

- `s06-en2` 把 `next to` 改成 `on`，将饼干盒旁边的碗误解为饼干盒上的碗。
- `s06-en4` 交换了操作物和参照物，改写后要求拿饼干盒。
- `s06-zh1` 保留位置关系，将饼干盒译为 `cookie jar`。严格匹配判错，需要在仿真中进一步判断实体歧义是否影响抓取。

以上三项都生成了合法 JSON。实验应同时关注槽位、回退和执行指标。后续若根据这些错误更新数据或模型，请另建未见测试集。

### 复核与重跑

[逐条输出](../results/qwen05/)中只统一了模型名、适配器路径及毫秒数的小数位。包含解析失败时的原始输出和实际回退文本。无需下载权重即可从项目根目录重新计分。

```bash
for split in dev test; do
  for group in base lora; do
    python -m pi_improve.report --split "$split" --cache "results/qwen05/$split-$group.jsonl"
  done
done
```

复训使用 README 的语言环境，`MODEL` 指向上方给出的快照。适配器路径应为空。不同硬件和库版本可能引起解码差异。

```bash
llm=.venv-llm/bin/python
MODEL=/path/to/Qwen2.5-0.5B-Instruct
"$llm" -m pi_improve.train_lora --offline --model "$MODEL" --epochs 3 --output runs/qwen05-lora
for split in dev test; do
  "$llm" -m pi_improve.language --offline --model "$MODEL" --split "$split" \
    --mode structured --output "runs/qwen05-$split-base.jsonl"
  "$llm" -m pi_improve.language --offline --model "$MODEL" --split "$split" \
    --mode structured --adapter runs/qwen05-lora --output "runs/qwen05-$split-lora.jsonl"
done
```

## 仿真与工程检查

| 项目 | 执行范围 |
|---|---|
| 数据 | 核对 19 个任务名和 BDDL 文件。真实 LIBERO-Para 元数据中匹配并去重得到 372 条改写，仅覆盖 g08。 |
| LIBERO | g08 原句及第一条中文改写、s06 和 o07 原句。4 个回合均能读取双相机及机器人状态、等待物体稳定并执行 2 步空动作。生成并检查了视频首帧。 |
| LIBERO-CF | 10 个 Object 场景，各取第一个初态、两个目标，20 次检查均能读取谓词和接触信号。稳定后 10 对仿真状态摘要完全相同。只执行空动作，尚未实测正确放入和错误放入的轨迹。 |
| 动作引导 | 固定系数的融合、同噪声、种子重放、遮罩以及变换顺序均有单测。额外用 JAX 0.5.3 CPU 和策略替身在 3 个系数、3 个种子、每种 4 次调用上与上游 TF-CAG 进行对照，36 组输出一致。 |
| 通信 | 用上游 WebSocket 服务与客户端在回环地址收发图像、状态及中文指令，策略替身返回两次不同种子的动作。 |
| 部署 | Bash 脚本通过语法检查，Linux Python 3.11 的仿真和 LLM 依赖清单通过解析。尚未在 Linux 上运行完整安装和六组实验。 |

本机仿真使用 Windows、Python 3.12、MuJoCo 3.2.3、robosuite 1.4.1 和 GLFW。临时环境在 robosuite 的 `utils` 目录放置相同版本的 `mujoco.dll`，通过 `macros_private.py` 关闭强制 EGL。仓库部署脚本面向 Linux。空动作运行使用 `smoke`，报告模块拒绝对它们计算成功率。

安装完仿真依赖后，可以单独检查上游 WebSocket 协议。该测试不会加载权重。

```bash
PYTHONPATH=.vendor/openpi/src .venv-sim/bin/python -m unittest discover -s tests -p check_transport.py -v
```

## 下一步验收

先在一张 24 GB GPU 上用 `base` 完成一个真实回合，核对策略输出、首轮预热、视频和显存采样，再执行 `fixed`、`adaptive` 和语言处理对照。默认 1.5B 模型、π₀.₅ 权重、24 GB 峰值及端到端成功率均未在当前机器上验证。
