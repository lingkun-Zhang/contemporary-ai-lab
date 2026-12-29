# Lab 4 · 德英机器翻译中的注意力与复读现象

[八页实验报告](report.pdf) · [模型实现](code/nmt/) · [实验汇总](results/) · [复现实验](#复现实验)

翻译同一句德文时，解码器每一步都需要重新分配对源句各位置的注意力吗？本实验在 Multi30k 上比较四种模型，再通过延迟和恢复注意力，检查读取时机与相邻词重复的关系。

## 主实验

测试集共 1,000 句。下表为种子 17、29、43 的 BLEU-4 均值与样本标准差。束搜索的束宽为 4，长度指数为 0.6。

| 模型 | 如何读取源句 | 贪心解码 | 束搜索 |
| --- | --- | ---: | ---: |
| A 末状态 GRU | 使用编码器末状态 | 28.57 ± 0.08 | 30.30 ± 0.31 |
| U 均值 GRU | 对有效位置取均值 | 28.26 ± 0.31 | 30.26 ± 0.24 |
| B 注意力 GRU | 每步按点积重新加权 | 39.24 ± 0.61 | 40.15 ± 0.60 |
| C Transformer | 用多头交叉注意力读取源句 | 39.00 ± 0.47 | 39.88 ± 0.46 |

束搜索下，B 比 U 平均高 9.90 分。按德语词数分组，最短组（≤8 词）的差距为 4.78 分，最长组（≥14 词）为 13.79 分。B 比 C 高 0.28 分，固定种子、对句子配对重采样得到的 95% 区间为 [−0.39, 0.95]，不足以确定两者谁更好。差值基于未舍入的分数计算，区间文件按 C 减 B 记录这组比较。

## 复读机制与解码实验

扩展实验增加了缩放点积 GRU（S），将 B 的点积除以 √448 后从头训练。扩展实验按八个种子配对。

- **人为延迟注意力后，能否在复读发生时纠正它？** 在验证集上，S 出现 496 个新增复读事件。只在首次复读的起始步恢复正常注意力，466 份译文当场停止复读，其中 335 份换了词且全句无复读。消除复读并不能保证换词正确。
- **正常翻译时，减少复读能否提高总分？** 在没有人工干预的贪心解码基线上加入自适应扣分，S 的 8,000 条测试译文中，含相邻重复词的译文从 105 条降至 19 条。BLEU-4 平均提高 0.025 分，种子与句子联合重采样的 95% 区间为 [−0.0007, 0.0624]。复读减少了，整体译质的改善仍不确定。这里复用了主实验测试集。

## 查看原始汇总

仓库中的 `results/` 保存本次实验的汇总表。复跑时，脚本会在 `code/results/` 生成新结果。仓库未收录数据集、逐句输出或权重。

| 实验 | 汇总表 |
| --- | --- |
| 三种子主实验 | [训练与梯度](results/paper/summary.csv) · [五项指标](results/official_test/summary.csv) · [配对区间](results/official_test/intervals.csv) · [句长分组](results/official_test/length_effect.csv) |
| 八种子扩展 | [翻译质量](results/final8/summary.csv) · [逐种子差值](results/final8/contrasts.csv) · [注意力延迟](results/final8/lag/summary.csv) |
| 固定前缀与自由生成 | [扰动量匹配](results/closing/perturb/effects.csv) · [上下文匹配](results/closing/context/effects.csv) · [即时复制](results/closing/immediate/summary.csv) · [单步干预](results/closing/restore/matrix.csv) · [恢复统计](results/closing/restore/recovery.csv) |
| 自适应解码 | [五种解码方法](results/closing/adaptive/summary.csv) · [配对比较](results/closing/adaptive/paired.csv) |

## 快速核对原理与实现

安装依赖并进入 `code` 后，可以用 `python -B -X utf8 -m unittest discover -s tests -p test_report_math.py -v` 运行五项数值测试，不需要下载数据。各项使用合成输入和随机初始化的权重，验证公式与实现的对应关系。完整模型指标见报告第 5、6、8 页。

| 报告 | 实现位置 | 检查内容 |
|---|---|---|
| 式（1） | `nmt/data.py`、`nmt/inference.py` | 同一目标句逐步条件概率的乘积与一次输入全部正确前缀所得的联合概率相符 |
| 式（2） | `nmt/core.py` | 平滑标签与交叉熵的手工计算，排除填充位置 |
| 式（3） | `nmt/gru.py` | 按 PyTorch 门控顺序重算一次状态更新，验证时保留偏置 |
| 式（4） | `nmt/gru.py` | 去除填充后按位置重算点积注意力、上下文、融合与输出投影 |
| 式（5） | `nmt/transformer.py` | 逐头重算带掩码的缩放点积、拼接与输出投影 |
| 第 5.4 和 6.5 节 | `nmt/search.py`、`nmt/adaptive_decode.py` | 贪心与束搜索、候选生成和基于注意力重叠的评分 |

## 复现实验

请先进入仓库中的 `lab4/` 目录。所有命令均使用同一套 Python 3.11 环境，实际运行使用 Python 3.11.7、PyTorch 2.14.1+cu126、Windows 11 和 RTX 4060 Laptop GPU（8 GB）。先安装适合本机的 PyTorch 2.6 或更新版本。与实验机不同的组合尚未逐一测试。绘图使用微软雅黑或 Noto Sans CJK SC。

```sh
python -m pip install -r requirements.txt
cd code
python -B -X utf8 -m unittest discover -s tests
python -B -X utf8 -m tools.prepare --download
python -B -X utf8 -m tools.batch_audit
```

- 单元测试使用合成数据，可以在下载之前运行。数据准备使用固定版本的 [Multi30k](https://huggingface.co/datasets/bentrevett/multi30k/tree/4589883f3d09d4ef6361784e03f0ead219836469) 和 [DeBERTa](https://huggingface.co/microsoft/deberta-large-mnli/tree/7296194b9009373def4f7c5dad292651e4b5cf4e)。后者仅为评分模型，权重约 1.62 GB。翻译模型均从头训练。
- 离线复现时，先按 `tools/prepare.py` 的 `OBJECTS` 列表将两份快照中列出的所有原文件分别放入 `code/data/multi30k/` 和 `code/models/deberta-large-mnli/`，包括各自的 README。准备命令去掉 `--download` 即可。脚本检查文件指纹和 29,000 / 1,014 / 1,000 的原始划分，只从训练集拟合联合 BPE。后续命令均在 `code/` 下执行，无需联网。
- 请使用常规模式运行 Python，保留断言检查。不同硬件、PyTorch 或 CUDA 版本可能影响具体轮次、耗时、译文和事件数。每次独立复跑在新目录启动，使用本次生成的分词器和模型指纹。训练、评估与回放请使用同一设备和配套文件。

### 三个种子的主实验与调参

```sh
python -B -X utf8 replay.py train
python -B -X utf8 experiments.py tune
python -B -X utf8 replay.py validate
python -B -X utf8 replay.py test
python -B -X utf8 experiments.py plots
```

- `train` 用 17、29、43 三个种子训练 A（末状态）、U（均值）、B（点积注意力）、C（自写 Transformer）的最终配置，共 12 份模型。三种 GRU 各有 6,036,224 个参数，C 有 6,051,840 个。每次训练都重新设定种子，保存批次顺序摘要。用贪心验证 BLEU-4 选轮次，同分取更低的验证 NLL。
- `tune` 另训三个种子的 A、U、B 原学习率组和种子 17 的 C 高 dropout 组，共 10 份模型。并用初始 GRU 配置和原 C 在种子 17 对照束宽 4 的两个长度指数。此处重放既定参数组合，不自动重选配置。
- `validate` 在验证集同时评估贪心和束宽 4，写出本次 12 份权重与分词器的指纹清单 `results/frozen.json`。`test` 核验清单后按相同设置评估测试集。复查主结果只需 `train`、`validate`、`test`。完整绘图还需要 `tune` 提供的学习率对照。
- `plots` 生成曲线与句长图，回放三个 B 的验证集注意力延迟实验，再输出热图。主实验各命令末尾可加 `--cpu`。若仅需快速检查训练流程，准备好资源后可以单独运行 `python -B -X utf8 -m nmt.check`。

### 八个种子的扩展实验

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
2. `score8` 加载 24 个 B、S、C 按验证集选出的模型，核对各配对种子的批次顺序与选模结果，在验证集与已用于主实验的测试集上完成两种解码和五项指标，进行种子与句子的联合配对抽样。扩展实验沿用已知测试集，仅作补充比较。
3. `lag` 需要主实验的 `plots` 先生成 `results/attention_lag/`。它回放冻结 B 和 S 的验证集延迟实验，再做逐步匹配总变差距离的扰动和上下文向量匹配对照。`copy` 依赖 `lag`，改用相同的真实英文前缀，测当前步的复制概率。`restore` 同样依赖 `lag`，从本次生成的译文中识别新增复读，再复查单步恢复和自由生成时的整词复读率。三者均只分析验证集。
4. `adaptive` 只依赖 `score8`，在无人工延迟的验证和测试翻译上，对照原译、直接去重、只选无复读、固定扣分、自适应扣分。仅给改动的译文重算逐句 BERTScore，语料指标仍覆盖全部句子。

### 从报告定位到输出

下表路径相对于 `code/results/`。种子目录以 17 为例。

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

如果训练中断，再次运行会检查现有目录。已完整训练且配置一致的组可复用，未完成的训练组应先单独备份并移至其他位置，再运行对应阶段。若更换权重、分词器或设备，请在独立目录从头生成相应结果，避免混用前次缓存。
