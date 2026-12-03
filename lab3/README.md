# CIFAR-10 图像分类实验

在 32×32 的 CIFAR-10 图像上，ResNet18 加入通道注意力（SE）与 Cutout 后，三个种子的测试准确率为 **95.64% ± 0.04%**。单加 SE 的平均变化为 −0.02 个百分点，单加 Cutout 提高 0.95 个百分点。把模型放到 CIFAR-10.1 v6 上再测，只加 Cutout 的配置达到 89.50%，略高于二者并用的 89.23%。[五页实验报告](report/report.pdf) · [报告正文与图表](report/report.md)

下表的准确率为三个种子的均值。

| 实验 | 条件与结果 | 逐种子记录 |
|---|---|---|
| 定面积遮挡 | 固定覆盖 25% 的像素。加入整块遮挡训练后，四块遮挡测试的准确率在余弦衰减组从 62.75% 升至 92.43%，在恒定学习率组从 54.67% 升至 80.09%。 | [遮挡与学习率](results/mask-lr-ablation.json) |
| 学习率与早停 | 无遮挡 ResNet18 训练 100 轮。恒定 0.1 得到 86.21%，余弦衰减得到 94.54%。 | [学习率对照与早停回放](results/lr-ablation.json) |
| 按置信度转交 | 用验证集设定阈值。测试时实际转交 25.74% 的图，整体准确率为 95.29%，同预算随机转交的期望为 91.53%。 | [转交、纠错与计算量](results/cascade/results.csv) |

## 复算转交实验

从仓库根目录进入 `lab3/`，再运行以下命令。仓库附有两个模型的测试预测和 TinyCNN 的验证预测。用 CPU 和 NumPy 即可复算。

```bash
python -m pip install numpy
python scripts/replay_cascade.py results/cascade --budget 0.25
```

把预算改成 `0.1` 或 `0.5` 可复算报告表 11。脚本先用验证集确定阈值，再对测试图使用同一阈值。输出中 `fixed` 是转交后纠正的张数，`newly_wrong` 是原本判对、转交后判错的张数。

## 从头训练

实验使用 Python 3.10.21、PyTorch 2.14.1（CUDA 12.6）和 NumPy 2.2.5。CIFAR-10 原始训练集按类别拆成 45,000 张训练图和 5,000 张验证图，划分种子为 42。模型种子取 0、1、2。在 `lab3/` 运行以下命令，训练一个 TinyCNN，再用验证集选出的权重评估官方测试集。

```bash
python -m pip install -r requirements.txt
python -m cifar_lab download
python -m cifar_lab train --config configs/A_tinycnn.json --seed 0 --run-name A_tinycnn_seed0 --device auto
python -m cifar_lab freeze --runs runs/A_tinycnn_seed0 --output tiny_manifest.json
python -m cifar_lab evaluate --manifest tiny_manifest.json --device auto
```

训练曲线、逐轮记录与检查点位于 `runs/A_tinycnn_seed0/`。若中途停止，在原训练命令后加 `--resume runs/A_tinycnn_seed0/last.pt`。数据下载到本地 `data/`，模型权重由训练生成。[CIFAR-10 数据来源](https://www.cs.toronto.edu/~kriz/cifar.html)

在 `lab3/` 运行 `python -m unittest discover -s tests` 可检查数据划分、模型、评估和断点续训。在 `lab3/experiments/geometry/` 和 `lab3/experiments/gaussian/` 也可分别运行这条命令，检查遮挡面积和随机增强。本次 Windows Anaconda 环境遇到 Intel OpenMP 重复初始化，使用 PowerShell 设置 `$env:MKL_THREADING_LAYER='SEQUENTIAL'` 后通过。

## 训练配置与逐轮记录

| 实验 | 次数 | 代码或配置 |
|---|---:|---|
| TinyCNN、ResNet18、SE、Cutout 的主实验 | 13 | [主模型配置](configs/) |
| TinyCNN 上的 Cutout 复验 | 5 | [轻量模型配置](configs/F_tinycnn_cutout16.json)，复用主实验的一个种子 |
| 固定遮挡面积，改变训练布局 | 9 | [定面积遮挡](experiments/geometry/configs/) |
| 加高斯噪声，有无遮挡分别训练 | 6 | [噪声增强](experiments/gaussian/configs/) |
| 固定学习率，有无遮挡分别训练 | 6 | [基础模型](configs/B_constant.json) · [整块遮挡](experiments/geometry/configs/G_square_constant.json) |

两个扩展目录保留了各自实验时的训练代码。在 `lab3/` 下载数据后，可按下例运行整块遮挡组。加噪组在 `lab3/experiments/gaussian/` 运行，配置见上表。

```bash
cd experiments/geometry
python -m cifar_lab train --config configs/G_square16.json --seed 0 --device auto
```

[训练索引](results/runs.csv)列出全部 39 次训练，[逐轮数据](results/history/)按运行名对应。索引中的准确率以 0 到 1 的小数表示。扩展实验的评估指标按下表查找。

## 按报告查结果

| 位置 | 记录 |
|---|---|
| 表 2–4，模型、学习率与早停 | [官方测试](results/runs.csv) · [CIFAR-10.1 v6](results/cifar10_1_v6.json) · [学习率对照](results/lr-ablation.json) |
| 表 5–6，分类错误 | [逐类准确率](results/paired/per_class.csv) · [错误变化](results/paired/per_seed.csv) · [高置信错判与人类投票](results/human_votes/) |
| 第 5 节，遮挡与噪声 | [固定模型、改变测试遮挡](results/mask_geometry/) · [表 7 的定面积遮挡训练](results/training_geometry_reduced/test_per_seed.csv) · [表 8 的加噪对照](results/paired/factorial_per_seed.csv) |
| 表 9，BatchNorm 与学习率 | [BatchNorm 刷新](results/bn_control/) · [恒定学习率的遮挡对照](results/mask-lr-ablation.json) |
| 表 10–12，推理预算与测速 | [25% 预算结果](results/cascade/results.csv) · [其他预算的复算命令](#复算转交实验) · [RTX 4060 Laptop GPU 四轮计时](results/cascade/timings.csv) |

CIFAR-10.1 v6 脚本需要 B、C、D、E 各三个种子的本地权重和官方测试预测。原实验分两批冻结并评估。脚本用这两份清单核对官方测试记录，再用合并清单加载外部测试的权重。

| 清单位置（相对于 `lab3/`） | 模型和种子 |
|---|---|
| `runs/_research/final_study_manifest.json` | B、E 各三个种子，C、D 的种子 0。原实验同时包含 A 的种子 0。 |
| `runs/_supplementary/additional_clean_manifest.json` | C、D 的种子 1、2。 |
| `runs/_supplementary/combined_frozen_manifest.json` | 上面两份清单的全部运行。 |

重跑时，按表中分组用 `python -m cifar_lab freeze --runs <运行目录列表> --output <清单路径>` 生成清单，再用 `python -m cifar_lab evaluate --manifest <清单路径> --device auto` 分别评估前两份清单。已完成的官方测试记录须搭配其原清单使用。若已按 TinyCNN 示例单独评估过 A，可只把 B、C、D、E 纳入这三份清单。最后在 `lab3/` 执行 `python scripts/evaluate_cifar10_1.py --device auto`。
