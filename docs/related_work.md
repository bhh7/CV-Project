# 相关工作与借鉴范围

[← 项目首页](../README.md)

这里整理项目已有文献调研中的主要来源，不把实现整合宣称为新基础模型。

| 工作 | 与本项目的关系 | 借鉴边界 |
|---|---|---|
| [3DGS](https://arxiv.org/abs/2308.04079) | 显式 Gaussian 场景及共同优化后端 | 遵循上游许可证，未自行实现 rasterizer |
| [VGGT](https://arxiv.org/abs/2503.11651)、[VGGT-Ω](https://arxiv.org/abs/2605.15195) | Part 1 的两种学习式初始化 | 采用预训练权重，未从头训练 |
| [i3dgs](https://github.com/graphdeco-inria/i3dgs) | Part 2 full/sparse 重建，Part 3 起点 | 层级模型导入固定叶节点后的渲染语义需要披露 |
| [GeoQuery](https://arxiv.org/abs/2605.12399) · [代码](https://github.com/Xiaoc7/GeoQuery) | 冻结的几何引导图像修复器 | 对齐相机约定、共享内参和参考深度；不是我们训练的新 diffusion |
| [BRPO / AdaGS](https://arxiv.org/abs/2602.21535) | Hao Wang 相关工作：双向参考、对应置信度、修复与 Gaussian 稳定化 | v1/v2 是同一研究记录；我们的 splat/support/gain 是简化诊断，未复现其完整对应与 adapter 训练 |
| [GSExplorer](https://arxiv.org/abs/2611.01543v2) | Hao Wang 相关工作：持久 3D 状态、跨轮一致性与选择性更新 | 世界生成允许的新内容不应直接当作真实场景重建证据；未复现其大规模训练 |
| [Difix3D+](https://arxiv.org/abs/2503.01774) | 图像修复和伪观测回灌的区别 | 2D 后处理变好不自动等于 3D 变好 |
| [GAPS](https://arxiv.org/abs/2609.23436) | 对生成观测做几何与一致性控制 | 门控与生成—重建循环本身不能宣称首创 |

本项目目前的贡献重点是：严格划分与修复数据问题、可追溯的共同评测、必要主对照、以及对生成修复何时有效的实证诊断。参考图重投影与生成修复的一轮下游结果见[配对消融](next_steps.md)。
