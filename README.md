# π₀.₅ 能听懂换了说法的指令吗？

这个项目用同一组机械臂初始状态测试两个问题。

- **换个说法**。把标准英文换成口语或中文，Qwen 翻译、结构化改写和 LoRA 微调能否减少操作失败？
- **换个目标**。同一桌面分别要求把牛奶和番茄酱放进篮子，π₀.₅ 的动作会跟着指令改变吗？固定和自适应的反事实动作引导如何影响错抓与耗时？

| LIBERO Goal | LIBERO Spatial | LIBERO Object | LIBERO-CF Object |
|:---:|:---:|:---:|:---:|
| ![碗放到盘子上](docs/scenes/g08.png) | ![选饼干盒旁的黑碗](docs/scenes/s06.png) | ![牛奶放进篮子](docs/scenes/o07.png) | ![同场景切换指定目标](docs/scenes/cf0.png) |
| 把碗放到盘子上 | 选饼干盒旁的黑碗 | 把牛奶放进篮子 | 牛奶与番茄酱二选一 |

以上是本机真实 MuJoCo 仿真的初始画面。**还没有 π₀.₅ 的成功率结果**。图中尚未执行模型动作。[本地验证记录](docs/validation.md)列出已测项目和已知限制。

本地用 Qwen2.5-0.5B 做了第一组语言实验。在 3 个留出任务的 27 条指令上，LoRA 微调前后五字段完全匹配数从 1 条变为 18 条。微调后仍有 9 条解析错误，主要集中在空间关系和参照物上。[逐条预测](results/qwen05/)可直接复核。

## 设计与预算

目标环境为 Linux x86_64、Python 3.11、单张 RTX 3090 或 4090 24 GB，配合兼容 CUDA 12 的驱动和可用的 EGL。需要 Git、curl 和 [uv](https://docs.astral.sh/uv/)。不需要真机。

1. **离线处理语言**。Qwen2.5-1.5B-Instruct 读取单条用户指令，生成英文命令或五个语义字段。LoRA 仅更新 Qwen 的注意力投影。缓存通过原始文本与样本 ID 绑定，解析失败时保留原句和失败标记。
2. **单卡执行动作**。Qwen 退出后，JAX 服务加载一个 [pi05_libero](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero) 权重，批量为 1。可选的两路引导共用噪声，串行采样。策略接收两路 RGB、8 维机器人状态和指令，每 5 步重规划。仿真客户端独立运行。
3. **配对评测**。记录指令、初态编号、稳定后的仿真状态摘要、噪声种子、延迟、动作分歧与成败。物体真值、任务名、金标槽位和成功谓词均留在评测端。报告拒绝不完整或无法配对的实验。

[数据与 LIBERO-Para](docs/data.md) · [Qwen 与 LoRA](docs/language.md) · [固定 TF-CAG 和自适应引导](docs/guidance.md) · [验证与局限](docs/validation.md)

## 先跑一个回合

以下命令都从仓库根目录执行。在云端预留模型权重、三个隔离环境和仿真资产所需的磁盘空间。默认权重需要能访问 Hugging Face 和 OpenPI 的 Google Cloud Storage。

```bash
git clone https://github.com/xyy04Free/pi_improve.git
cd pi_improve
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl
bash scripts/setup.sh sim
.venv-sim/bin/python -m unittest discover -s tests -v
.venv-sim/bin/python -m pi_improve.evaluate --backend plan --trials 10
.venv-sim/bin/python -m pi_improve.evaluate --backend smoke --ids g08-canonical \
  --out runs/sim-check --video
```

`plan` 只列出实验规模。`smoke` 加载真实场景，等待 10 步后执行 2 步空动作并保存视频，成功值留空。仿真正常后再准备策略环境。

```bash
bash scripts/setup.sh policy
bash scripts/run.sh base runs/one --ids g08-canonical --trials 1 --video
.venv-sim/bin/python -m pi_improve.report runs/one
```

`run.sh` 在本机回环地址启动服务，先用合成输入预热，再运行客户端，结束时关闭该服务。首轮可能需要下载权重并编译。设置 `CHECKPOINT=/path/to/pi05_libero` 可指定含 `params/` 和 `assets/` 的本地 JAX 权重。`PORT` 默认 8000，`STARTUP_TIMEOUT` 默认 3600 秒。日志和每秒一次的整卡显存采样位于 `runs/logs/`，采样可能漏掉瞬时峰值。

## 第一组对照实验

```bash
bash scripts/setup.sh llm
bash scripts/pilot.sh runs/pilot
```

默认 3 个测试任务，每个各取原始英文、英文改写、中文改写各一条，1 个初态，每种方法 9 回合，共 **54 回合**。先测试链路和耗时。需要更多初态时用 `TRIALS=10 bash scripts/pilot.sh runs/pilot-10`，共 540 回合。若需要调参，先用下方开发集命令，再冻结设置。

| 组名 | 输入 | 动作策略 | 对照目的 |
|---|---|---|---|
| raw | 直接输入 | base | 基准 |
| plain | 普通翻译 | base | 翻译本身的作用 |
| structured | 结构化改写 | base | 语义字段的作用 |
| fixed | 直接输入 | fixed | 复现 TF-CAG 的推理规则 |
| adaptive | 直接输入 | adaptive | 随动作分歧调整引导系数 |
| combined | 结构化改写 | adaptive | 两项改动的联合效果 |

脚本复用同目录的语言缓存。更换模型、数据、代码或参数时使用新的目录。输出 `report.md` 中的成功率按回合计，Δ 为相对第一个方法的百分点差，W/L 表示同一回合由败转胜和由胜转败的数量。p50/p95 是每次策略查询的往返毫秒数，不含离线改写。回退次数按回合重复计入，语言评分按指令计。

## 单独训练与评估 LoRA

```bash
llm=.venv-llm/bin/python
sim=.venv-sim/bin/python
"$llm" -m pi_improve.train_lora --output runs/qwen-lora --epochs 3
"$llm" -m pi_improve.language --mode structured --adapter runs/qwen-lora \
  --split dev --output runs/lora-dev.jsonl
"$sim" -m pi_improve.report --split dev --cache runs/lora-dev.jsonl

# 先在 dev 检查两个任务的原句和中文改写
bash scripts/run.sh base runs/dev-base --split dev --ids g02-canonical g02-zh1 s08-canonical s08-zh1
TAU=0.25 SCALE=2 bash scripts/run.sh adaptive runs/dev-guided --split dev \
  --ids g02-canonical g02-zh1 s08-canonical s08-zh1 --cache runs/lora-dev.jsonl
"$sim" -m pi_improve.report runs/dev-base runs/dev-guided
```

LoRA 仅使用 14 个训练任务的 126 条指令。开发集 2 个任务 18 条，测试集 3 个任务 27 条。这个留出划分只约束本项目的语言训练。π₀.₅ 检查点已在 LIBERO 上微调。下面对全部 27 条指令进行等条件比较，每组 270 回合。

```bash
"$llm" -m pi_improve.language --mode structured --split test --output runs/before.jsonl
"$llm" -m pi_improve.language --mode structured --adapter runs/qwen-lora \
  --split test --output runs/after.jsonl
for name in before after; do
  "$sim" -m pi_improve.report --cache "runs/$name.jsonl"
  bash scripts/run.sh base "runs/test-$name" --cache "runs/$name.jsonl" --trials 10
done
"$sim" -m pi_improve.report runs/test-before runs/test-after
```

## 同场景换目标

```bash
bash scripts/setup.sh cf
sim=.venv-sim/bin/python
"$sim" -m pi_improve.counterfactual
"$sim" -m pi_improve.evaluate --backend smoke --data runs/cf.jsonl \
  --ids cf05-0 cf05-1 --out runs/cf-check --video
for mode in base fixed adaptive; do
  bash scripts/run.sh "$mode" "runs/cf-$mode" --data runs/cf.jsonl --trials 1
done
"$sim" -m pi_improve.report runs/cf-base runs/cf-fixed runs/cf-adaptive
```

[LIBERO-CF-Object](https://github.com/yuffish/VLA-CF/tree/8280a500a01f7f7d45efe202cb416ca362aa8c1a) 有 10 个场景。使用每个场景的两个条件，在同一初态下分别要求完成反事实目标 `cf` 和对照目标 `control`。任一条件成立即停止，仅指定条件成立记为成功。报告分别统计指定物体接触、指定目标成功、另一目标成功，以及同场景两次都只完成各自指定目标的配对数。接触由 robosuite 的夹爪和物体碰撞几何体判定。对照指令及双目标配对统计是本项目扩展，结果不能直接当作上游论文的完整指标。

## 复现与故障排查

- `scripts/setup.sh all` 依次安装全部模块。上游仓库放在 `.vendor/`，OpenPI 使用其自己的 `uv.lock`，两个 LIBERO 版本按进程隔离。模拟器使用 CPU 版 PyTorch 加载初态，MuJoCo 可用 GPU 渲染。
- 每个回合单独原子写入 JSON。中断后用相同命令重跑，保留已完成的成功和失败回合。运行异常会另存错误记录并中止，修复后重跑缺失回合。不要让两个进程同时写同一目录。
- 显存不足时先确认没有残留 Qwen 或其他占卡进程。只启动一个策略服务，运行 `base` 单回合定位问题。减小 `--trials` 只节省总时间，无法降低模型本身的显存峰值。
- 无显示器的服务器需要 EGL。确认 `nvidia-smi` 和驱动正常，容器应提供图形库。已有可用 X 显示时可试 `MUJOCO_GL=glx`。脚本不对公网开放模型服务。
- 代码依据 [OpenPI](https://github.com/Physical-Intelligence/openpi)、[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)、[VLA-CF](https://github.com/yuffish/VLA-CF)、[LIBERO-Para](https://github.com/cau-hai-lab/LIBERO-Para) 和 [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) 的公开接口设计。使用各自权重与数据时遵守上游许可。
