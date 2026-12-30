# Lab 4 复现说明

[实验首页](README.md) · [报告图表与数据](results/README.md) · [主实验脚本](code/replay.py) · [调参与扩展脚本](code/experiments.py)

| 复查范围 | 运行阶段 | 训练次数 |
| --- | --- | ---: |
| 核对五个公式或运行全部单元测试 | [环境与单元测试](#环境与单元测试)，无需下载语料 | 0 |
| 表 3 和图 3 的基础测试结果 | 准备数据后依次运行 `train`、`validate`、`test` | 12 |
| 基础实验、调参及图 1–4 | 运行[主实验](#主实验与调参)的五个阶段 | 22 |
| 加上八种子扩展实验 | 继续运行[扩展实验](#八种子扩展实验)的六个阶段，需要 CUDA | 40 |

训练次数为从头复现的累计次数。只想查看报告数值时，可以直接打开[实验数据](results/README.md)。

## 环境与单元测试

使用同一个 Python 3.11 环境，先安装适合本机的 PyTorch 2.6 或更新版本。实验环境为 Python 3.11.7、PyTorch 2.14.1+cu126、Windows 11 和 RTX 4060 Laptop GPU（8 GB）。绘图使用微软雅黑或 Noto Sans CJK SC。

从仓库根目录开始。装好[依赖](requirements.txt)后，本文后续命令都在 `lab4/code/` 下执行。

```sh
cd lab4
python -m pip install -r requirements.txt
cd code
```

只运行五项公式测试，使用合成输入与随机初始化的模型权重。

```sh
python -B -X utf8 -m unittest discover -s tests -p test_report_math.py -v
```

运行[全部单元测试](code/tests/)也不需要下载数据。

```sh
python -B -X utf8 -m unittest discover -s tests
```

## 公式与实现

左列链接到对应的数值测试，中列链接到模型或损失函数。

| 报告 | 实现位置 | 检查内容 |
| --- | --- | --- |
| [式（1）](code/tests/test_report_math.py#L27) | [GRU 解码](code/nmt/gru.py#L55) · [Transformer 解码](code/nmt/transformer.py#L114) | 逐步计算与一次输入全部正确前缀所得的目标句联合概率是否一致 |
| [式（2）](code/tests/test_report_math.py#L38) | [损失函数](code/nmt/core.py#L44) | 用平滑标签手算交叉熵，排除填充位置 |
| [式（3）](code/tests/test_report_math.py#L46) | [GRU 层](code/nmt/gru.py#L34) | 按 PyTorch 的门控顺序计算一次状态更新，保留偏置 |
| [式（4）](code/tests/test_report_math.py#L60) | [点积注意力](code/nmt/gru.py#L68) | 排除填充位置后重算权重、上下文向量、融合与输出投影 |
| [式（5）](code/tests/test_report_math.py#L76) | [多头注意力](code/nmt/transformer.py#L35) | 逐头重算带掩码的缩放点积、拼接与输出投影 |

第 5.4 节的[贪心与束搜索](code/nmt/search.py)和第 6.5 节的[自适应解码](code/nmt/adaptive_decode.py)另有独立实现。

## 准备数据

```sh
python -B -X utf8 -m tools.prepare --download
python -B -X utf8 -m tools.batch_audit
```

- 数据准备使用固定版本的 [Multi30k](https://huggingface.co/datasets/bentrevett/multi30k/tree/4589883f3d09d4ef6361784e03f0ead219836469) 和 [DeBERTa](https://huggingface.co/microsoft/deberta-large-mnli/tree/7296194b9009373def4f7c5dad292651e4b5cf4e)。后者仅为评分模型，权重约 1.62 GB。翻译模型均从头训练。
- 离线复现时，先按[数据准备脚本](code/tools/prepare.py)的 `OBJECTS` 列表将两份快照中列出的所有原文件分别放入 `code/data/multi30k/` 和 `code/models/deberta-large-mnli/`，包括各自的 README。准备命令去掉 `--download` 即可。脚本检查文件指纹和 29,000 / 1,014 / 1,000 的原始划分，只从训练集拟合联合 BPE。准备完成后无需联网。
- 请使用常规模式运行 Python，保留断言检查。不同硬件、PyTorch 或 CUDA 版本可能影响具体轮次、耗时、译文和事件数。每次独立复跑在新目录启动，使用本次生成的分词器和模型指纹。训练、评估与回放请使用同一设备和配套文件。

## 主实验与调参

只复查表 3 的测试分数和图 3 的分组结果时，依次运行 `train`、`validate`、`test` 即可。生成图片还需要 `tune` 和 `plots`。这五条命令均可在末尾加 `--cpu`。

```sh
python -B -X utf8 replay.py train
python -B -X utf8 experiments.py tune
python -B -X utf8 replay.py validate
python -B -X utf8 replay.py test
python -B -X utf8 experiments.py plots
```

- `train` 用 17、29、43 三个种子训练 A（末状态）、U（均值）、B（点积注意力）、C（自写 Transformer）的最终配置，共 12 份模型。三种 GRU 各有 6,036,224 个参数，C 有 6,051,840 个。每次训练都重新设定种子，保存批次顺序摘要。用贪心验证 BLEU-4 选轮次，同分取更低的验证 NLL。
- `tune` 另训三个种子的 A、U、B 原学习率组和种子 17 的 C 高 dropout 组，共 10 份模型。并用初始 GRU 配置和原 C 在种子 17 对照束宽 4 的两个长度指数。此处重放既定参数组合，不自动重选配置。
- `validate` 在验证集同时评估贪心和束宽 4，写出本次 12 份权重与分词器的指纹清单 `results/frozen.json`。`test` 核验清单后按相同设置评估测试集。
- `plots` 生成曲线与句长图，回放三个 B 的验证集注意力延迟实验，再输出热图。

若想先检查训练流程，准备好数据后可以单独运行 `python -B -X utf8 -m nmt.check`。它用 32 个训练样本检查四个模型能否拟合这个小批次。

## 八种子扩展实验

在上述五个阶段完成后运行，需要支持 CUDA 的 PyTorch 及 GPU。每行均可单独运行，上游阶段的文件需保留。

```sh
python -B -X utf8 experiments.py train8
python -B -X utf8 experiments.py score8
python -B -X utf8 experiments.py lag
python -B -X utf8 experiments.py copy
python -B -X utf8 experiments.py restore
python -B -X utf8 experiments.py adaptive
```

1. `train8` 复用原三种子的 B 和 C，补训 101、151、201、251、301 的 B 和 C，再为全部八个种子训练缩放点积 GRU（S）。S 仅在 softmax 前将点积除以 √448，使用相同的初始参数，从头训练。该阶段增加 18 份模型。完整复现合计 40 次训练。
2. `score8` 需要 `train8` 和主实验的 `test` 结果。它加载 B、S、C 按验证集选出的 24 个模型，核对各配对种子的批次顺序与选模结果，在验证集与已用于主实验的测试集上完成两种解码和五项指标，进行种子与句子的联合配对抽样。扩展实验沿用已知测试集，仅作补充比较。
3. `lag` 需要 `score8` 的结果和主实验 `plots` 生成的 `results/attention_lag/`。它回放冻结 B 和 S 的验证集延迟实验，再做逐步匹配总变差距离的扰动和上下文向量匹配对照。`copy` 依赖 `lag`，改用相同的真实英文前缀，测当前步的复制概率。`restore` 同样依赖 `lag`，从本次生成的译文中识别新增复读，再复查单步恢复和自由生成时的整词复读率。三者均只分析验证集。
4. `adaptive` 只依赖 `score8`，在无人工延迟的验证和测试翻译上，对照原译、直接去重、只选无复读、固定扣分、自适应扣分。仅给改动的译文重算逐句 BERTScore，语料指标仍覆盖全部句子。

## 输出文件

[公开汇总](results/README.md)在 `lab4/results/`，复跑结果在 `lab4/code/results/`。公开版的 `official_test/` 对应复跑的 `test/`。其中 `length_effect.csv` 的句长分组与 B−U 差值在公开表中写作 `group`、`B_minus_U`，在[复跑输出](code/nmt/aggregate.py#L27)中写作 `setting`、`delta`。

下表路径相对于复跑结果目录，种子目录以 17 为例。

| 复查内容 | 输出 |
|---|---|
| 数据与训练 | `audit.json`、`alt_s17/B/config.json`、`history.csv`、`best.json`，后两项与配置同目录 |
| 训练时间和梯度 | `paper/summary.csv`、`paper/curves.png`、`paper/gradients.png` |
| 学习率、dropout 与束搜索调参 | `base_s17/summary.json`、`alt_s17/summary.json`、`drop_s17/diagnostics.csv` 和各组 `eval/val_b4_a*/` 下的指标 |
| 主实验与句长效应 | `val/summary.csv`、`test/summary.csv`、`test/intervals.csv`、`test/length_effect.csv`、`paper/length.png` |
| 译例和三种子延迟 | `alt_s17/B/predictions.jsonl` 中的原始行号、`attention_lag/summary.csv`、`attention_lag/adjacent.csv`、`paper/lag.png` |
| 八种子翻译与全量延迟 | `final8/summary.csv`、`final8/contrasts.csv`、`final8/lag/summary.csv` |
| 固定前缀和局部干预 | `closing/perturb/effects.csv`、`closing/context/effects.csv`、`closing/immediate/summary.csv` |
| 自由生成和单步恢复 | `closing/restore/` 下的 `matrix.csv`、`recovery.csv`、`recovery_cases.csv` |
| 自适应解码 | `closing/adaptive/` 下的 `summary.csv`、`paired.csv`、`comparison.csv`、`changes.csv` |

公开版的 `paper/epochs.csv`、`paper/tuning.csv` 和 `paper/lag.csv` 是为核对报告另行整理的表。复跑时可从各次训练的 `history.csv`、`best.json` 和三种子延迟实验的 `attention_lag/by_seed.csv`、`attention_lag/adjacent.csv` 查到对应记录。脚本不会另外生成这三张整理表。

## 中断后继续

如果训练中断，再次运行会检查现有目录。已完整训练且配置一致的组可复用，未完成的训练组应先单独备份并移至其他位置，再运行对应阶段。若更换权重、分词器或设备，请在独立目录从头生成相应结果，避免混用前次缓存。
