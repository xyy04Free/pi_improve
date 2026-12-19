# Qwen 指令改写和 LoRA 训练

选择 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) 作为默认文本模型。单卡 24 GB 上先训练或生成缓存，进程退出后再启动 π₀.₅。Qwen 不接收相机图像。给定同一条指令，模型输出可以跨不同仿真初态复用。

## 准备环境

下面的命令均从项目根目录执行。建议在 Linux 上为语言模型独立创建 Python 3.11 环境。示例使用 PyTorch CUDA 12.6 轮子，驱动不适配时先按 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/) 选择同版本的兼容轮子。

```bash
python3.11 -m venv .venv-llm
source .venv-llm/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements/llm.txt
export CUDA_VISIBLE_DEVICES=0
```

首次运行需要下载权重。已准备好本地模型快照时，给后文的训练和改写命令都加上 `--model /path/to/snapshot --offline`，并保持同一基座版本。CPU 小规模检查可加 `--device cpu`。默认设备为 CUDA，无卡时命令会报错。

## 两种改写方法

先在开发集上比较普通翻译和槽位解析。这里没有更新模型参数。

```bash
python -m pi_improve.language --mode plain --split dev --output runs/plain-dev.jsonl
python -m pi_improve.language --mode structured --split dev --output runs/structured-dev.jsonl
```

- `plain` 让模型生成一条英文命令，只检查是否是含英文字母的单行可打印 ASCII 文本。
- `structured` 要求五个字符串字段。模型仅得到固定系统说明和当前的 `instruction`。解析器检查 JSON 键、动作、对象、空间关系、参照物与去向的语法，再依据统一模板还原英文命令。不会根据任务名或标注修正答案。
- `relation` 和 `reference` 一起出现，定位操作前的物体。当前支持 `on` 和 `next to`。`destination` 仅在放置动作中出现，包含介词和冠词。结构化分支仅支持[语料说明](data.md)中的单步任务，暂不处理多阶段命令。
- 生成上限为 128 个新 token，使用贪心解码。缓存保留原句、输出原文、送入策略的 `prompt`、解析结果、错误及耗时。遇到格式错误时，`ok=false`，使用原句并保留该样本。显存不足等运行时错误直接终止。已有输出路径会被拒绝，以免混合不同实验。
- `ok=true` 仅代表格式通过。若模型输出了语法正确但错误的物体或位置，评估仍应记录这次语义错误。应单独统计槽位完全匹配率，并在相同初态下比较机械臂成功率。缓存中的 `latency_ms` 含单条生成和解析，不含加载模型，首条可能包含预热。

## 微调结构化分支

```bash
python -m pi_improve.train_lora --output runs/qwen-lora --epochs 3 --accumulate 8 --lr 1e-4 --seed 42
python -m pi_improve.language --mode structured --split dev --adapter runs/qwen-lora --output runs/lora-dev.jsonl
```

[PEFT LoRA](https://pypi.org/project/peft/0.17.1/) 仅训练 Qwen 注意力层中 `q_proj` 和 `v_proj` 的低秩增量，秩 8、缩放参数 16、丢弃概率 0.05。基座参数冻结，支持时加载 BF16，否则使用 FP32。微批大小为 1，默认每 8 条指令更新一次，不足 8 条的末组按实际条数平均梯度。标签只监督紧凑 JSON 与回复结束标记，系统提示和用户指令位置均为 `-100`。单条训练序列超过 512 token 会停止，避免截断答案。

使用 `data/instructions.jsonl` 中的 126 条 train 样本。可以给两个命令传 `--data` 指定同格式语料。目录中保存的是适配器及训练记录 `training.json`，记录包含训练子集摘要、参数、逐轮平均损失和峰值 CUDA 张量分配字节数。该值不含驱动和部分缓存。数据量有限，训练损失下降并不能证明泛化提升。

冻结超参数后再生成测试集缓存，原始指令组无需提供缓存。

```bash
python -m pi_improve.language --mode plain --output runs/plain.jsonl
python -m pi_improve.language --mode structured --output runs/structured.jsonl
python -m pi_improve.language --mode structured --adapter runs/qwen-lora --output runs/lora.jsonl
python -m pi_improve.report --cache runs/structured.jsonl
python -m pi_improve.report --cache runs/lora.jsonl
deactivate
```

切到仿真客户端环境后可执行 `python -m pi_improve.evaluate --backend plan --cache runs/lora.jsonl` 查看将发送给策略的指令。每次使用一个缓存，保持任务、初始状态、种子和控制步数预算一致。

## CPU 小模型检查

可以先在开发集的两条中文指令上检查缓存和评分流程。以下命令的 `MODEL` 指向 [Qwen2.5-0.5B-Instruct 固定快照](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) 的本地目录。该检查没有启动机械臂仿真。

```bash
source .venv-llm/bin/activate
export MODEL=/path/to/Qwen2.5-0.5B-Instruct
mkdir -p runs
python - <<'PY'
from pathlib import Path
import json
from pi_improve.language import rows_from

rows = rows_from(Path("data/instructions.jsonl"), "dev")
with Path("runs/two-dev.jsonl").open("x", encoding="utf-8") as f:
    for row in rows:
        if row["id"] in {"g02-zh1", "s08-zh1"}:
            print(json.dumps(row, ensure_ascii=False), file=f)
PY
for mode in plain structured
do
  python -m pi_improve.language --model "$MODEL" --offline --device cpu \
    --data runs/two-dev.jsonl --split dev --mode "$mode" --output "runs/two-$mode.jsonl"
  python -m pi_improve.report --data runs/two-dev.jsonl --split dev --cache "runs/two-$mode.jsonl"
done
```

在 Windows、Python 3.12、PyTorch 2.7.1、Transformers 4.57.3 上以 CPU FP32 运行上述两条指令。最初只用英文系统提示时，两种方法各有两条回退。随后加入双语说明、回答格式提示，结构化分支另加两个独立示例。当前代码实测如下。

| 开发样例 | 普通翻译 | 结构化改写 |
|---|---|---|
| g02-zh1，葡萄酒瓶放到柜顶 | 输出含 `shelf`，丢失柜顶语义 | 将目标位置误填到初始关系，检查失败后保留原句 |
| s08-zh1，盘子旁的黑碗放到盘子上 | 输出含 `on the plate beside the plate`，位置含混 | 格式合规，但将杯子当作操作对象 |

普通翻译回退 0/2，结构化回退 1/2，结构化槽位全匹配 0/2。这两条样例用于调整提示词，说明了格式合规与语义正确的差别。两个示例中的名词也可能被模型错误照搬，可在开发集对比微调前后的错误类型。默认 1.5B 模型和 24 GB 卡的实际表现仍需单独测量。

另外用随机初始化的单层微型 Qwen2 在 CPU 上跑通了单样本 LoRA 更新、保存和重载，并检查了生成失败的回退路径。这项检查仅验证训练与推理代码衔接。
