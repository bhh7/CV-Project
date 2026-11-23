# 课程提交要求核查与补充材料

核查日期：2026-11-23。仓库已有三部分核心实验、两轮主对照和数据隔离说明；CPU 完整性检查与四项几何测试通过。当前仍不能作为全课程最终完成声明：仓库为私有，正式 CVPR 报告尚未包含在仓库，部分复现和耗时证据也有缺口。

本次仅新增文件，保留现有 README、代码、结果和文档。依据本地任务书《Project 4 Generative Sparse-View 3D Reconstruction》第2至6页及课程提醒文件核对，核查基线 commit 记录在 [补充来源清单](../supplements/course_20261123/additions_manifest.json)。

## 按要求核对

| 要求 | 当前证据 | 后续动作 |
|---|---|---|
| 三个必做场景及额外数据 | Part1 21组、四个额外场景，Part2六组 full/sparse，Part3三场景两轮 | 保留不同 cohort 与相机数量说明 |
| Part1 三种初始化、ATE、渲染质量和收敛 | 现有最终表、pose表及 Re10k 五阶段表 | 补齐其余18组的逐阶段数值；已有统计不能替代完整曲线 |
| 运行时间比较 | 本次补充21组历史 Part1 初始化/训练时间及计时范围 | 按范围解释，不能直接宣布严格速度胜负；Part2运行时间仍需从原日志补齐 |
| Part2 full/sparse 比较 | 图像指标、保存相机上的ATE、opacity覆盖代理已列出 | 正式报告补相同测试视角可视化和局限，覆盖代理不是实际3D几何完整度 |
| Part3 两轮闭环及一致性融合 | 现有21条主结果、gated/direct对照、部分seed复验 | 主结果使用当前相机起点，历史视频不混入主实验 |
| 全部25项文献的 review and cite | 现有相关工作涵盖部分核心方法，本次新增25项核对清单与原文转录 | 正式报告逐项阅读、评述并引用；清单本身不构成完成综述 |
| 公开 GitHub 仓库与说明 | 当前仓库仍为 private；README 已有依赖、入口、权重来源和可视化 | 仓库所有者处理公开状态；本次保持设置与现有README |
| 6至8页正式 PDF | 仓库中未发现 PDF 或正式论文 LaTeX 源码 | 用官方CVPR模板完成正文，参考文献另计；摘要末尾写真实GitHub链接 |
| 可选演示视频 | 本次补充三段历史测试序列 MP4 及 videos.zip | Canvas 可提交该视频ZIP，正式报告需标明历史cohort |

## 历史演示视频

- [Dl3dv 原闭环对比](../assets/videos/historical_20261118/Dl3dv-2_heldout_comparison.mp4)：39帧，4 fps。
- [Re10k 原闭环对比](../assets/videos/historical_20261118/Re10k-1_heldout_comparison.mp4)：35帧，4 fps。
- [Waymo 原闭环对比](../assets/videos/historical_20261118/Waymo-405841_heldout_comparison.mp4)：25帧，4 fps。
- [Canvas命名的 videos.zip](../assets/videos/historical_20261118/videos.zip)。解压后是三段MP4与帧数清单。

视频展示真实GT、初始模型、三轮生成增强与6k真实图像对照，来自2026-11-18组员历史闭环实验。Re10k 是旧5-camera起点；不是当前仓库10-camera Re10k主实验、独立gated/direct两轮或参考图回灌的新视频。序列由已有测试相机渲染排列构成，不是新生成的连续相机轨迹。图示缩放不参与数值指标计算。

## 历史运行时间和 GPU 依赖

[Part1历史时间表](../supplements/course_20261123/part1_historical_timing.csv) 只提取初始化、训练、训练含渲染评估及补评估字段，保留原始 experiment_id 和计时范围，不搬运旧LPIPS。21组源PSNR/SSIM与当前最终表一致性检查阈值为1e-4，仅用于确认对应实验，不代表时间已按共享GPU负载归一化。[来源与范围](../supplements/course_20261123/part1_timing_provenance.json)。

[GPU观察依赖](../requirements-gpu-observed-supplement.txt) 从现有运行环境记录选取。它补充CPU依赖文件，不是完整lockfile，也不等于已经在新GPU机器端到端验证。CUDA扩展、COLMAP、第三方仓库的修补源、训练名单、获授权权重和R0绑定仍需按 [复现说明](reproduction.md) 恢复。不要去掉原有哈希和备份receipt检查。

## 最终提交前

完成6至8页CVPR正文、全部25项参考文献、摘要末尾仓库链接，并整理GitHub链接、最终PDF及选做视频提交Canvas。课程截止时间为2026-12-11 23:59。arXiv与项目网页为可选；没有上传arXiv不构成必做缺项。按课程提醒准备4分钟展示录像，演示渲染视频不能自动代替口头展示录像。
