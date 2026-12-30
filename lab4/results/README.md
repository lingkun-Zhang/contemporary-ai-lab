# 报告图表与实验数据

[返回 Lab 4](../README.md) · [实验报告](../report.pdf) · [复现说明](../REPRODUCE.md)

按报告页码排列。点击图名可查看原图，点击数据名称可查看 CSV。分数保留了计算时的精度，差值在舍入前计算。

## 基础实验

主实验使用种子 17、29、43。A、U、B 分别为末状态、均值和点积注意力 GRU，C 为 Transformer。

| 页码与图表 | 数据 | 如何核对 |
| --- | --- | --- |
| 第 3 页 [图 1 训练曲线](paper/curves.png) | [逐轮记录](paper/epochs.csv) | 选 `group=main`，取前 23 轮。每个模型按轮次对三个种子求均值。 |
| 第 3 页 表 1 训练效率 | [耗时与收敛](paper/summary.csv) | `common_` 开头的列对应第 23 轮。`median_epoch_sec` 为单轮耗时中位数，`median_train_sec_to_27` 为首次达到 27 分的累计训练时间中位数。 |
| 第 4 页 [图 2 梯度与裁剪](paper/gradients.png) | [逐轮记录](paper/epochs.csv) | 选 `model=B`，比较 `main` 和 `lr_control` 前 21 轮的 `grad_norm`、`clip_fraction`。汇总表中 `B_original` 为学习率 0.001 的对照组。 |
| 第 4 页 表 2 学习率 | [验证分数](paper/tuning.csv) | 每个种子按选中轮次取贪心验证 BLEU-4。`seed=mean` 是三种子均值，`mean_AB` 只对 A 和 B 取平均。 |
| 第 5 页 表 3 正式测试 | [五项指标](official_test/summary.csv) · [配对区间](official_test/intervals.csv) | `test_b4_a0.6` 为束搜索，`test_b1_a0` 为贪心。区间表记录的是 C−B，换成 B−C 时应将上下限取负并交换顺序。 |
| 第 5 页 [图 3 句长效应](paper/length.png) | [分组分数](official_test/length_effect.csv) | 按德语词数分组。`count` 为句数，`B_minus_U` 为组内束搜索 BLEU-4 的平均差值。 |

[训练曲线与梯度图](../code/nmt/paper_curves.py) · [评分代码](../code/tools/evaluate.py) · [句长分析](../code/nmt/paper_length.py)

## 注意力与复读

图 4 和第 6.1 节沿用主实验的三个种子。从第 6.2 节起增加 101、151、201、251、301，按八个种子配对。S 是将 B 的点积除以 √448 后重新训练的模型。

| 页码与图表 | 数据 | 如何核对 |
| --- | --- | --- |
| 第 6 页 [图 4 注意力热图](paper/lag.png) | [三种子延迟实验](paper/lag.csv) | 图中是验证集第 230 句，B，种子 29。全验证集复读句比例取 `adjacent_rate`，按 `condition` 求三种子均值。 |
| 第 6 页 表 4 正常翻译 | [翻译分数](final8/summary.csv) · [配对差值](final8/contrasts.csv) | 测试集束搜索选 `split=test`、`decode=beam4`。在差值表选 `contrast=S-B`、`metric=BLEU-4`，均值为 0.574 分。 |
| 第 6 页 第 6.2 节 | [八种子延迟实验](final8/lag/summary.csv) | 分别查看 B、S 的最大注意力权重均值 `peak` 和验证分降幅 `bleu_loss`。 |
| 第 7 页 表 5 固定前缀 | [NLL 增量](closing/perturb/effects.csv) · [复制与预测](closing/immediate/summary.csv) | 前者选 `sample=all`、`dose=0.25`、`measure=delta_nll`。后者选 `mode=tv25`，将 `repeat` 和 `correct` 乘 100 得到百分数。 |
| 第 7 页 第 6.3 节 | [上下文向量匹配](closing/context/effects.csv) | 选 `term=lag-spatial`，比较 `all`、`absolute` 和 `relative` 三行的 `gap_S_minus_B`。 |
| 第 7 页 表 6 自由生成 | [前缀与当前步](closing/restore/matrix.csv) | 选 `variant=S`、`subset=paired`，读取 NN、ND、DN、DD 的 `word` 列。首字母指前缀，次字母指当前步，N 表示正常，D 表示延迟。 |
| 第 7 页 第 6.4 节 | [单步恢复](closing/restore/recovery.csv) | 选 `variant=S`、`cohort=new`、`seed=pooled`。新增复读 496 份，`removed` 为 466，`clean_strict` 为 335。 |
| 第 8 页 表 7 正常翻译中的防复读 | [五种方法](closing/adaptive/summary.csv) · [配对检验](closing/adaptive/paired.csv) | 在 `split=test` 下查看 `BLEU-4` 和 `adjacent_total`。配对表中 `primary=True` 的两行给出 S 的自适应扣分与原译之差，`joint_lo`、`joint_hi` 为 95% 区间端点。 |

表 5 统计当前步的子词概率，表 6 统计整词复读的位置比例，表 7 统计含复读的译文份数。同一句中有多处复读，表 7 也只计一份。

[图 4 绘制](../code/nmt/case_maps.py) · [扰动对照](../code/nmt/closing_perturb.py) · [固定前缀](../code/nmt/closing_immediate.py) · [单步恢复](../code/nmt/closing_restore.py) · [自适应解码评估](../code/nmt/closing_adaptive_eval.py)

## 数据来源

[逐轮记录](paper/epochs.csv)保留主实验和调参共 22 次训练的全部 603 轮。`main` 为最终配置，`lr_control` 为 GRU 学习率对照，`dropout_control` 为 C 的 dropout 对照。`selected=1` 标出每次训练选中的轮次。

本目录保存报告使用的汇总和四张原图。独立复跑会写入 `lab4/code/results/`，具体对应关系见[输出文件](../REPRODUCE.md#输出文件)。仓库未附训练语料、逐句译文或模型权重。
