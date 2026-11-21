# 结果索引

[← 项目首页](../README.md)

所有 CSV 均为 UTF-8。PSNR/SSIM 越高越好，LPIPS 越低越好。保留原有小数以方便核验，不表示具有同等测量精度。

| 文件 | 内容 | 使用边界 |
|---|---|---|
| [part1_final.csv](part1_final.csv) | 7 场景 × 3 初始化，30k | 18 组团队重评测汇总 + 3 组 corrected Re10k 本地重评测 |
| [part1_team_remeasurement.json](part1_team_remeasurement.json) | 18 组、90 阶段的确认统计 | 不含 90 阶段完整数值 |
| [part1_re10k_convergence.csv](part1_re10k_convergence.csv) | corrected Re10k 三方法五阶段 | 与旧重复数据实验分开 |
| [part1_pose.csv](part1_pose.csv) | 三种初始化的位姿误差 | 参考单位，不确认米制；不把参考相机都称为 GT |
| [part2_baseline.csv](part2_baseline.csv) | 11-16 full/sparse 六组 | Re10k sparse 为旧 5/10 保存相机；是版本化基线 |
| [part2_refinement_audit.csv](part2_refinement_audit.csv) | 门槛与真实视图追加优化 | experiment/stage 必须同时识别；不合并不同预算 |
| [part3_main.csv](part3_main.csv) | 三场景独立两轮，21 条记录 | seed 0；当前 Re10k 为 10-camera R0 |
| [part3_seed_repeats.csv](part3_seed_repeats.csv) | 两场景 × 3 seeds × 2 rounds × 2 branches | 24 条含与主表重复的 seed 0，不能再次算独立样本 |
| [part3_development_per_image.csv](part3_development_per_image.csv) | 9 development 帧 × 11 变体 | 99 对，未更新 3D，非 final test |
| [part3_development_means.csv](part3_development_means.csv) | 上表的 33 个组均值 | 每组只有 3 张相关帧 |
| [supplementary_team_trajectory.csv](supplementary_team_trajectory.csv) | 组员三轮历史轨迹 | Re10k 旧 5-camera，不能混进当前主表 |
| [supplementary_planning.csv](supplementary_planning.csv) | 第三轮 fixed vs active | 相同 pseudo 数量，单 seed |
| [supplementary_planning_deltas.json](supplementary_planning_deltas.json) | active − fixed 等比较 | historical alpha 比较仅描述性 |
| [part3_feedback.csv](part3_feedback.csv) · [逐图](part3_feedback_per_image.csv) | 两场景 5 组新增训练，167 次测试图评测 | 第一轮、seed 0，与主表第一轮配对 |
| [part3_matched_mask.json](part3_matched_mask.json) | DL3DV 同掩码配对差值与逐图胜出数 | 39 张测试图 |
| [provenance.json](provenance.json) | 原证据来源与 SHA256 | 标识保留备份，不暴露私人部署路径 |
| [release_checksums.json](release_checksums.json) | 本次发布的文件 hash | 不包含自身；用于检查交付完整性 |

原始 PNG、完整 checkpoint 与 optimizer state 留在已有恢复备份。公开包不覆盖或修改这些原件。
