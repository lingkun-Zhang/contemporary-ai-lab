# CIFAR-10 图像分类实验

在 32×32 的 CIFAR-10 图像上，ResNet18 加入通道注意力（SE）与 Cutout 后，三个种子的测试准确率为 **95.64% ± 0.04%**。单加 SE 的平均变化为 −0.02 个百分点，单加 Cutout 提高 0.95 个百分点。把模型放到 CIFAR-10.1 v6 上再测，只加 Cutout 的配置达到 89.50%，略高于二者并用的 89.23%。[五页实验报告](report/report.pdf) · [报告正文与图表](report/report.md)

本实验还比较了遮挡形状、学习率和推理预算。表中准确率为三个训练种子的均值。

| 问题 | 条件与结果 | 逐种子记录 |
|---|---|---|
| 用整块遮挡训练，能识别被分散遮住的图吗？ | 固定覆盖 25% 的像素。四块遮挡测试上，余弦衰减组由 62.75% 升至 92.43%，恒定学习率组由 54.67% 升至 80.09%。 | [遮挡与学习率](results/mask-lr-ablation.json) |
| 保持初始学习率会怎样？ | 无遮挡 ResNet18 训练 100 轮。恒定 0.1 得到 86.21%，余弦衰减得到 94.54%。 | [学习率对照与早停回放](results/lr-ablation.json) |
| 哪些图值得再算一次？ | TinyCNN 将置信度最低的一批图交给大模型。实际转交 25.74%，整体准确率 95.29%，同预算随机转交的期望为 91.53%。 | [转交、纠错与计算量](results/cascade/results.csv) |

## 复算转交实验

从本目录运行。仓库附有两个模型的测试预测和小模型的验证预测。复算只需要 NumPy，使用 CPU 即可。

```bash
python -m pip install numpy
python scripts/replay_cascade.py results/cascade --budget 0.25
```

把预算改成 `0.1` 或 `0.5` 可复算报告表 11。脚本先用验证集确定阈值，再对测试图使用同一阈值。输出中 `fixed` 是转交后纠正的张数，`newly_wrong` 是原本判对、转交后判错的张数。

## 从头训练

实验使用 Python 3.10、PyTorch 和 CIFAR-10 官方 Python 数据包。原始训练集按类别拆成 45,000 张训练图、5,000 张验证图，划分种子为 42。模型种子取 0、1、2。下例训练第一个 TinyCNN，并用验证准确率最高的权重评估官方测试集。

```bash
python -m pip install -r requirements.txt
python -m cifar_lab download
python -m cifar_lab train --config configs/A_tinycnn.json --seed 0 --run-name A_tinycnn_seed0 --device auto
python -m cifar_lab freeze --runs runs/A_tinycnn_seed0 --output tiny_manifest.json
python -m cifar_lab evaluate --manifest tiny_manifest.json --device auto
```

训练曲线、逐轮记录与检查点位于 `runs/A_tinycnn_seed0/`。若中途停止，在原训练命令后加 `--resume runs/A_tinycnn_seed0/last.pt`。训练用的图像和模型权重在本地生成。[CIFAR-10 数据来源](https://www.cs.toronto.edu/~kriz/cifar.html)

在主目录运行 `python -m unittest discover -s tests` 可检查数据划分、模型、评估和断点续训。两个扩展目录也可以用同一条命令检查遮挡面积及随机增强。在本次 Windows 的 Anaconda 环境中，测试时遇到 Intel OpenMP 重复初始化，使用 PowerShell 设置 `$env:MKL_THREADING_LAYER='SEQUENTIAL'` 后通过。

## 39 次训练的记录

| 实验 | 次数 | 代码或配置 |
|---|---:|---|
| TinyCNN、ResNet18、SE、Cutout 的主实验 | 13 | [主模型配置](configs/) |
| TinyCNN 上的 Cutout 复验 | 5 | [轻量模型配置](configs/F_tinycnn_cutout16.json)，复用主实验的一个种子 |
| 固定遮挡面积，改变训练布局 | 9 | [定面积遮挡](experiments/geometry/configs/) |
| 加高斯噪声，有无遮挡分别训练 | 6 | [噪声增强](experiments/gaussian/configs/) |
| 固定学习率，有无遮挡分别训练 | 6 | [基础模型](configs/B_constant.json) · [整块遮挡](experiments/geometry/configs/G_square_constant.json) |

两个扩展目录各自保留实验时的训练实现。从本目录下载数据后，例如运行：

```bash
cd experiments/geometry
python -m cifar_lab train --config configs/G_square16.json --seed 0 --device auto
```

[训练索引](results/runs.csv)逐行列出种子、训练轮数和最佳验证轮次，[训练曲线原始数据](results/history/)按运行名对应。索引中的准确率取值为 0 到 1。部分扩展训练另行评估，官方测试准确率一栏留空，其结果见[遮挡布局](results/training_geometry_reduced/test_per_seed.csv)和[噪声与遮挡](results/paired/factorial_per_seed.csv)。

冻结权重后还做了 [BatchNorm 统计量刷新](results/bn_control/)、[人类投票与高置信度错例](results/human_votes/)、[逐类误差分析](results/paired/per_class.csv)和 [CIFAR-10.1 v6 外部测试](results/cifar10_1_v6.json)。报告中的 GPU 延迟来自 RTX 4060 Laptop GPU；[四轮计时记录](results/cascade/timings.csv)保留了单图与批量测量。
