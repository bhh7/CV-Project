# 课程文献核对清单

课程要求在正式报告中 review and cite 全部参考文献。现有 [相关工作](related_work.md) 主要讨论已使用的方法；以下列出任务书全部 25 项，补齐报告写作时需要覆盖的范围。原文见 [课程参考文献转录](../supplements/course_20261123/course_reading_list.txt)。本清单不表示已经完成全部论文的阅读或评述。

| 任务书编号 | 工作 | 可讨论的位置或与本项目的关系 |
|---|---|---|
| [1] | COLMAP | Part 1 classical SfM |
| [2] | Mip-NeRF 360 | Additional dataset |
| [3] | GeoQuery | Part 3 implemented image restoration |
| [4] | LingBot-Map | Streaming geometry alternative |
| [5] | HorizonStream | Streaming geometry alternative |
| [6] | S3PO-GS | Part 2 SLAM alternative |
| [7] | SenCache | Route B acceleration alternative |
| [8] | Video to world | Consistency under inconsistent observations |
| [9] | 3DGS | Common Gaussian reconstruction backend |
| [10] | Tanks and Temples | Additional dataset |
| [11] | DA3 | Depth and geometry diagnostic |
| [12] | DL3DV | Mandatory scene source |
| [13] | TeaCache | Route B acceleration alternative |
| [14] | Scaffold-GS | Alternative Gaussian representation |
| [15] | i3dgs | Part 2 implemented sparse/full framework |
| [16] | Waymo | Mandatory scene source |
| [17] | VGGT | Part 1 foundation initialization |
| [18] | VGGT-Omega | Part 1 scaled foundation initialization |
| [19] | Pi3 | Alternative geometry foundation model |
| [20] | Difix3D+ | Image restoration and reconstruction loop |
| [21] | GenFusion | Video generation reconstruction loop |
| [22] | GSFixer | Route B video restoration alternative |
| [23] | HI-SLAM2 | Part 2 SLAM alternative |
| [24] | BRPO | Confidence-aware pseudo-view fusion reference |
| [25] | Wavelet-GS | Alternative Gaussian representation |

正式报告应解释所用方法与相应替代方案的关系，并注明没有实现的方案。Route A 的实现不需要再跑 Route B 或其加速，但相关研究仍应在文献部分讨论。数据集论文与方法论文均需引用。任务书第19项的显示名称是 Pi3-X，而参考文献标题是 Pi3；正式引用时应核对实际论文与实现，不能自动视为同一版本。
