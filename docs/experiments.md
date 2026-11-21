# 实验说明

[← 项目首页](../README.md)

## Part 1：初始化如何影响重建

输入训练 RGB，通过 COLMAP、VGGT、VGGT-Ω 分别估计相机与初始点云，再进入共同的 3DGS 优化后端。三种方法的相机/点云初始化不同，后端与评测口径保持一致。参考相机用于对齐与评测，不作为未知位姿初始化的答案。

必做场景为 Waymo-405841、Dl3dv-2、Re10k-1；额外评测 TandT truck/train、Mip360 bonsai/garden。最终统一评测在 30k。后四个场景确实有结果，见 [完整表](../results/part1_final.csv)。

Re10k 原课程包 279 个文件仅有 177 种 RGB 内容，存在跨 split 重复；之后从作者公开数据恢复对应的 279 帧，并验证 RGB 全部唯一，再运行新实验。我们保留课程派生的 holdout8：244 train / 35 test。它不是 RealEstate10K 官方的逐帧测试划分；原数据集的 train/test 是片段级划分。

结果表明，传统 SfM 在多数场景占优，但并非所有场景：Re10k 上 VGGT-Ω 明显更好。低 COLMAP 分数本身不能证明所有 SfM 都失败，也不能仅凭渲染质量断言位姿正确。

18 组非 Re10k 实验已完成五阶段重评测：1k/3k/7k/15k/30k，共 2,925 对；新 LPIPS 有 17/18 组单调下降，18/18 的最低检查点均为 30k。Waymo PSNR/SSIM 随优化总体回落仍存在，不能用单一指标“收敛”代替综合分析。这一批完整阶段数值尚未纳入本次公开包，仅保留团队确认的统计和最终表。Re10k 的五阶段数值另有公开 CSV。

## Part 2：未知位姿 full 与 sparse

i3dgs 使用预训练模型辅助几何估计，同时对当前场景做 Gaussian 优化。下载预训练权重不等于场景已经重建完成；它也不意味着要从头训练基础模型。

| 场景 | full 输入 | sparse 输入 | 测试图像 | sparse 间隔 |
|---|---:|---:|---:|---:|
| Waymo-405841 | 174 | 20 | 25 | 10 |
| Dl3dv-2 | 267 | 11 | 39 | 30 |
| Re10k-1 | 244 | 10 | 35 | 30 |

间隔和 offset 遵循冻结的输入名单；不是把移除测试帧后的列表重新随意切片。输入帧数也不等于保存的关键帧数。

11 月 16 日基线保留为 [part2_baseline.csv](../results/part2_baseline.csv)，其中 Re10k sparse 仅保存 5/10 相机。排查发现视差门槛会影响关键帧接纳。后续 floor=0 实验保存了 10/10，native renderer 得到 PSNR 15.8210、SSIM 0.57789、LPIPS 0.27748。它是改变接纳门槛后的实验，不能悄悄替换旧表并当作完全同设置 full/sparse。

相关门槛和追加真实视图优化结果见 [审计表](../results/part2_refinement_audit.csv)。其中步骤是额外场景优化，不是训练 DA3/MegaLoc 权重。

## Part 3：两轮生成—重建，及必要主对照

选择任务书 Route A：从 sparse i3dgs 场景出发，渲染新视角，使用冻结的 GeoQuery 修复，将伪观测回灌场景。每个分支独立连续两轮，第二轮的生成来自自己第一轮的模型。

| 分支 | 每轮更新 | 作用 |
|---|---|---|
| control | 2,000 次真实视图更新 | 排除“只是多训练”的解释 |
| gated | 1,500 real + 500 pseudo | 一致性加权回灌 |
| direct | 1,500 real + 500 pseudo | 接纳所有有限生成视图、单位像素权重，隔离门控作用 |

共同 R0 使用 i3dgs 所有最细叶节点，转换 SH 排列；固定相机与 Gaussian 拓扑，不 densify。Part 2 存档不含可恢复的 Adam 历史，因此所有 Part 3 分支从同样的新 Adam 状态开始。不能将它称为无缝恢复 Part 2 optimizer。

当前 gate 使用 alpha、相对深度误差与真实参考重投影 RGB 差异。阈值分别为 0.5、0.1、0.25，最小视图接纳比例 0.01；pseudo 权重 0.1。它们是固定的工程设置，不是“保证正确”的概率或理论界限。实际配置见 [快照](../configs/part3_main.json)。

主实验 21 条记录包含三个 R0 和 18 个后续评测。种子复验只在 Re10k/Waymo 做了 0/1/2，固定 Part 2 R0，改变 Part 3 的采样/生成种子。不能据此声称跨数据集统计显著性。

组员的 fixed/active 第三轮消融提供了有价值的负结果：没有场景同时改善三指标，而且 Re10k 使用旧 5-camera 起点。保存在 supplementary 表，不能与当前 10-camera Re10k 混为一个主实验。

## 最新参考图诊断

每场景预先选 3 张 full-training 中非 sparse、非 test 的 development 图像。目标位姿来自对齐后的参考相机，仅用于诊断渲染；DA3 深度只看保存的 sparse 相机。没有把 development 真值图像送进生成器或回灌。

11 个变体：原始渲染；Gaussian/DA3 深度分别搭配 left、right、dual、warp、gain。

- dual：依据参考深度支持与遮挡，融合两个修复结果，无支持处退回原渲染。
- warp：仅重投影真实参考 RGB，无 diffusion，是判断生成器有无额外价值的必要对照。
- gain：仅保留相较原渲染降低真实参考 RGB 残差的 dual 修改。该残差不是目标 GT 误差。

36 次生成调用、99 对评测已完成。Re10k 的纯重投影较强；DL3DV 中 gain 的取舍更好；Waymo 中 gate 可能牺牲 LPIPS。三张相关图像不足以做最终方法选择；后续一轮三维重建在两个场景完成，见[独立测试结果](next_steps.md)。不能将这一实现称为完整复现 BRPO/AdaGS。
