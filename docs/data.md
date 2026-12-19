# 中英文指令与任务划分

[本地语料](../data/instructions.jsonl) 覆盖 LIBERO 的 19 个任务。每个任务有 1 条原始英文指令、4 条英文改写和 4 条中文改写。任务名与原始指令来自 [LIBERO 任务表](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/f78abd68ee283de9f9be3c8f7e2a9ad60246e95c/libero/libero/benchmark/libero_suite_task_map.py)，改写与槽位由本项目编写。该子集用于验证流程、观察错误类型和开展小规模 LoRA 实验，无法代表完整的 LIBERO 基准。

| 划分 | Goal | Spatial | Object | 任务数 | 指令数 |
|---|---|---|---|---:|---:|
| train | g00、g01、g04、g06、g07、g09 | s01、s03、s07、s09 | o01、o06、o08、o09 | 14 | 126 |
| dev | g02 | s08 | — | 2 | 18 |
| test | g08 | s06 | o07 | 3 | 27 |

前缀内的数字是上述任务表中的零起始编号。选择环境时使用 `suite` 和 `task`，避免套件顺序改变导致任务错位。以 `s06-zh2` 为例，后缀表示第二条中文改写。每行 JSON 包含以下信息。

| 字段 | 用途 |
|---|---|
| `id`、`split` | 唯一样本编号和数据划分 |
| `suite`、`task` | 套件和不含扩展名的任务文件名 |
| `kind` | `canonical` 原始英文、`en` 英文改写、`zh` 中文改写 |
| `instruction` | 提交给语言模型的唯一业务输入 |
| `slots` | 用于训练或离线评分的结构化标签 |

`slots.object` 是被操作的物体。`relation` 和 `reference` 描述物体的初始位置，例如 `next to` 和 `cookie box`。`destination` 表示放置目标，例如 `on the plate`。空缺字段统一填空字符串。同一个任务的九条指令共享标签。

## 如何判断是否泛化

- g08 把碗放到盘子上。训练集有把碗放到炉子和柜顶的任务，可观察模型会不会把目标替换成更熟悉的位置。
- s06 要求选择饼干盒**旁边**的黑碗。训练中的 s03 要求选择饼干盒**上面**的黑碗。两者的终点都是盘子，比较槽位时尤其要看 `relation`。
- o07 把牛奶放进篮子。训练集包含同类操作，没有以牛奶为目标的指令。

所有变体按任务整体分组。只用 train 训练，使用 dev 调参，冻结配置后评估 test。这里的留出只限制本项目实施的语言微调，π₀.₅ 的公开权重已在 LIBERO 上微调。三个测试任务采用不同场景，把它们用于语言变化测试时，应在同一任务和初态下对比。跨任务的成功率差异无法单独证明策略理解了目标变化。

验证语料可在项目根目录执行 `python -m unittest discover -s tests -p test_data.py -v`。测试检查样本编号、重复文本、跨集合任务与标签泄漏、原句和槽位转换。语法检查无法保证所有自然语言改写都语义等价，正式实验前仍需复核。

## 增补 LIBERO-Para 英文测试

[导入脚本](../data/import_para.py) 读取上游 [LIBERO-Para 元数据](https://github.com/cau-hai-lab/LIBERO-Para/blob/6338dd06aae4468553d736cbbf5354989de08fc4/metrics/libero_para_metadata.csv) 的 `original_instruction` 与 `new_instruction`。以原句匹配本项目测试集中的 Goal 任务，忽略上游 `eval` 序号。当前交集只有 g08。脚本过滤与现有指令重复的文本，并在忽略大小写、重复空白和末尾句号、问号、感叹号后去重。

```bash
mkdir -p runs
curl -fL https://raw.githubusercontent.com/cau-hai-lab/LIBERO-Para/6338dd06aae4468553d736cbbf5354989de08fc4/metrics/libero_para_metadata.csv \
  -o runs/libero_para_metadata.csv
python data/import_para.py --csv runs/libero_para_metadata.csv \
  --output runs/para-test.jsonl --limit 20 --seed 0
```

首次可用 `--limit 20` 抽取 20 条改写，额外保留 1 条原句。相同种子增大上限会保留之前的样本。省略上限时，实测从该版本 4092 条记录中匹配 386 条，得到 372 条唯一改写和 1 条原句。输出文件必须是新路径。请把这个子集独立评估，避免重复计算原句。

导入的改写附有 `source`、`source_line` 和 `slot_source=task`。槽位继承自对应任务，仅表示期望操作。上游未为每个句子单独标注这五个槽位，部分改写还可能引入额外修饰语。请将槽位匹配率解释为与任务目标的一致程度。该流程使用原始 LIBERO 环境和抽样后的文本，不复现完整的 LIBERO-Para 测试协议或 PRIDE 分数。
