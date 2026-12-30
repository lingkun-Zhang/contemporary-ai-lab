# Lab 4 · 德英机器翻译中的注意力与复读现象

[实验报告（PDF，8 页）](report.pdf) · [按图表查数据](results/README.md) · [快速检查](#快速检查) · [完整复现](REPRODUCE.md)

在 Multi30k 德译英任务中，我比较了四种模型读取源句的方式。随后固定训练好的模型，把注意力延迟一步，观察译文中为什么会出现连续重复的词。

## 基础实验（第 1–5 页）

测试集共 1,000 句。下表列出种子 17、29、43 的 BLEU-4 均值 ± 样本标准差。束搜索的束宽为 4，长度指数为 0.6。

| 模型与实现 | 如何读取源句 | 贪心解码 | 束搜索 |
| --- | --- | ---: | ---: |
| [A 末状态 GRU](code/nmt/gru.py#L61) | 使用编码器末状态 | 28.57 ± 0.08 | 30.30 ± 0.31 |
| [U 均值 GRU](code/nmt/gru.py#L63) | 对有效位置取均值 | 28.26 ± 0.31 | 30.26 ± 0.24 |
| [B 注意力 GRU](code/nmt/gru.py#L68) | 每步按点积重新加权 | 39.24 ± 0.61 | 40.15 ± 0.60 |
| [C Transformer](code/nmt/transformer.py#L16) | 用多头交叉注意力读取源句 | 39.00 ± 0.47 | 39.88 ± 0.46 |

束搜索下，B 比 U 平均高 **9.90 分**。按[德语句长分组](results/official_test/length_effect.csv)，最短组（≤8 词）相差 4.78 分，最长组（≥14 词）相差 13.79 分。B 和 C 只差 0.28 分，[配对区间](results/official_test/intervals.csv)包含零，尚难判断谁更好。差值用未舍入的分数计算。

[数据处理](code/tools/prepare.py) · [训练与选模](code/nmt/train.py#L54) · [贪心与束搜索](code/nmt/search.py) · [五项指标的实现](code/tools/evaluate.py) · [表 3 逐种子分数](results/official_test/summary.csv)

## 扩展实验（第 6–8 页）

**为什么会复读？** 固定 B 的参数，让解码器沿用上一步的注意力，验证集复读句比例从 1.31% 升到 71.50%。把注意力改为均匀分布，BLEU-4 降得更多，复读句却只占 0.76%。[查看同一句话的注意力热图](results/paper/lag.png) · [三种子数据](results/paper/lag.csv)

为检验这一现象，我把 B 的点积除以 √448 后从头训练，得到 S。下面的实验按八个种子配对，正常翻译沿用主实验测试集。

| 问题 | 结果 | 实现 |
| --- | --- | --- |
| 缩放点积后有何变化？ | S 的贪心测试 BLEU-4 比 B 高 0.648 分，但延迟一步时验证分下降更多。 | [点积缩放](code/nmt/readout_model.py#L12) · [注意力延迟](code/nmt/attention_lag.py) |
| 是前文还是当前一步引发复读？ | 两种前缀下，当前步延迟都会增加复读。S 有 496 份译文只在延迟后复读。恢复一步后有 466 份当场停止复读，其中 335 份换了词且全句无复读。 | [固定前缀](code/nmt/closing_immediate.py) · [单步恢复](code/nmt/closing_restore.py) |
| 正常翻译时，减少复读能提高译质吗？ | S 的 8,000 份贪心译文中，自适应扣分使复读句从 105 份降到 19 份。BLEU-4 只提高 0.025 分，95% 区间为 [−0.0007, 0.0624]，尚不能确定译质稳定提高。 | [自适应解码](code/nmt/adaptive_decode.py) · [表 7 数据](results/closing/adaptive/summary.csv) |

## 快速检查

[安装依赖](REPRODUCE.md#环境与单元测试)后，从 `lab4/` 目录运行以下命令即可核对报告中的五个公式，无需下载数据或使用 GPU。

```sh
cd code
python -B -X utf8 -m unittest discover -s tests -p test_report_math.py -v
```

[公式对应的代码与测试](REPRODUCE.md#公式与实现) · [主实验入口](code/replay.py) · [调参与扩展实验入口](code/experiments.py)
