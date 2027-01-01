# 时序预测选题：检索结果与创新点

从论文库和 2024–2026 年的时序预测文献里，找出可以改进的已有工作，并用小规模实验检验改进是否成立。

| 目录 | 内容 | 状态 |
|---|---|---|
| [`survey/`](survey/README.md) | 论文库 20 篇逐篇的可改进点；近期工作按主题整理；124 篇文献清单（`literature.csv`） | 完成 |
| [`idea-4-one-packet/`](idea-4-one-packet/README.md) | **创新点四（首选，应用方向）：一包就够。** 每个传感器只上传 11 字节，云端用冻结的 2026 年水平的预测器，精度平均不低于上传完整窗口（192 字节） | CPU 上能做的实验已完成（11 个数据集、44 组任务，加消融、丢包、换预测器）；官方规模的预测器要 GPU，尚未上真实链路 |
| [`idea-3-repair-the-input/`](idea-3-repair-the-input/README.md) | 创新点三（现作对照基线）：缺测、迟到、停传时只修补输入，预测模型不动 | 小实验成立，已接到 [T‑Mamba 第二版](https://github.com/unforgettablerep/t-mamba/tree/claude/dreamy-cannon-9kaol7)；原理是已知的统计事实，不再当作创新点 |
| [`idea-2-loss-norm/`](idea-2-loss-norm/README.md) | 创新点二（备选）：变换域损失的收益来自范数，不来自变换 | 小实验支持，新意有限 |
| [`idea-1-window-level/`](idea-1-window-level/README.md) | 创新点一（已降级）：RevIN 与不做归一化之间，窗口水平该信几分 | 换成 iTransformer 后不成立 |

所有实验都是 CPU 小实验，用来判断方向值不值得做，不能当作论文结果引用。各页都写明了没有成立的部分和停止条件。
