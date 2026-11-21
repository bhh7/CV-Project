# 复现与代码入口

[← 项目首页](../README.md)

## 公开包能够复现到哪一步

| 内容 | 当前可用性 |
|---|---|
| 汇总图、数值比较、代码阅读 | 公开文件足够，CPU 可运行 |
| 核心相机几何、输入隔离检查 | `tests/` 可运行，无需模型权重 |
| 原始图像指标重算 | 需要私有备份中的全部 render/GT 配对与固定指标环境 |
| 完整 GPU 实验重跑 | 核心代码已提供；仍需上游 CUDA 环境、授权权重、数据 manifest、R0 模型和新运行的完整来源绑定 |
| 精确续跑原历史实验 | 需要保留的 checkpoints、optimizer state、冻结配置和验证记录；GitHub 精选包不是恢复镜像 |

此次发布只整理已有实验，不重新训练。路径适配后的 GPU 脚本做了语法检查，没有在一台全新 GPU 机器上重新端到端验收。

## CPU 快速检查

从仓库根目录运行，Python 3.11+：

```bash
python -m pip install -r requirements-analysis.txt
python scripts/verify_release.py
python -m unittest discover -s tests
python scripts/plot_results.py
```

`verify_release.py` 校验组数、数值有效性、种子 0 与主表一致性、diagnostic 均值、文件 hash、Markdown 本地链接及代码语法。它不是对训练正确性的全面证明。

绘图只读取公开 CSV/固定样例，并写入 `assets/figures/`。Matplotlib/Pillow 版本不同可能改变 PNG 字节，公开 `release_checksums.json` 绑定的是发布时文件；重画后的字节不同不代表结果数值改变。

## 核心代码地图

| 入口 | 作用 |
|---|---|
| [`src/part1/pipeline.py`](../src/part1/pipeline.py) | prepare、COLMAP、assemble、train、summarize |
| [`src/part1/foundation.py`](../src/part1/foundation.py) | VGGT/VGGT-Ω 推理、估计几何导出 |
| [`src/part1/geometry.py`](../src/part1/geometry.py) | COLMAP I/O、相机约定与 Sim(3) 评测 |
| [`src/part1/gs_entry.py`](../src/part1/gs_entry.py) | 显式 split 和完整内参的共同 3DGS 入口 |
| [`scripts/launch_i3dgs_refinement.py`](../scripts/launch_i3dgs_refinement.py) | 视差门槛实验、bootstrap/optimizer 审计及真实视图追加优化 |
| [`scripts/evaluate_i3dgs_stages.py`](../scripts/evaluate_i3dgs_stages.py) | 原生 i3dgs 渲染、固定相机对齐、标准化三指标与恢复审计 |
| [`src/part3/protocol.py`](../src/part3/protocol.py) | 输入哈希、训练/测试隔离、视角插值与一致性权重 |
| [`src/part3/i3dgs_import.py`](../src/part3/i3dgs_import.py) | 导入 i3dgs 最细叶节点与保存相机 |
| [`src/part3/geoquery_adapter.py`](../src/part3/geoquery_adapter.py) | 冻结权重离线调用、相机约定转换 |
| [`scripts/run_part3_server_checked_20261119.py`](../scripts/run_part3_server_checked_20261119.py) | 训练、生成、评测的基础实现；有限值与恢复检查 |
| [`scripts/run_re10k_paired_20261120.py`](../scripts/run_re10k_paired_20261120.py) | 修正后 10-camera Re10k 与配对采样逻辑 |
| [`scripts/run_main_controls_20261120.py`](../scripts/run_main_controls_20261120.py) | 三场景独立两轮 real-only/gated/direct |
| [`scripts/run_seed_repeats_20261120.py`](../scripts/run_seed_repeats_20261120.py) | 固定 R0 的采样/生成种子复验 |
| [`src/part3/view_planning.py`](../src/part3/view_planning.py) | 训练参考重投影信号与视角评分 |
| [`scripts/reference_diagnostic.py`](../scripts/reference_diagnostic.py) | development 目标选择、生成与 99 对诊断评测 |
| [`scripts/geometry_checks.py`](../scripts/geometry_checks.py) | 整流、参考深度 splat、可见性与融合 |
| [`scripts/da3_depth.py`](../scripts/da3_depth.py) | sparse 估计位姿条件下的 DA3 深度与尺度对齐 |

`src/` 为原项目代码选择，运行脚本仅替换私人部署路径，保留日期以对应证据。原文件 hash 与修改范围见 [provenance](../results/provenance.json)。

## GPU 部署准备

参考已运行的 [主实验配置](../configs/part3_main.json) 与 [环境记录](../configs/part3_environment.json)，不要把 CPU 的 `requirements-analysis.txt` 当成训练环境。已运行 Part 3 使用 Linux、Python 3.12、PyTorch 2.6 / torchvision 0.21、CUDA toolkit 12.4 和 A6000 48GB。CUDA 驱动显示的支持版本不等于编译 toolkit 版本。

1. 按 [第三方清单](../THIRD_PARTY_NOTICES.md) 独立获取 Gaussian Splatting、i3dgs、GeoQuery、DA3 和对应权重。GeoQuery 适配器固定 revision `8439c4ffdf87783c9dbc29329c72df77ab13e01d`；renderer/SSIM 等源文件保留 hash 检查，不应跳过以迁就未知版本。
2. 恢复冻结的图像和 manifest；核对文件/像素哈希与 train/test 隔离。不要用简单文件排序猜测 render 与 GT 配对。
3. 提供 R0 的 native i3dgs 模型、metadata 和相机文件。对 Re10k 使用 10/10 保存相机的 corrected 模型；验证对应源、映射和导出，而不是把旧 5-camera checkpoint 改名。
4. 服务器路径现在通过 `CV_PROJECT_ROOT`（默认仓库根）、`RE10K_CORRECTED_MODEL` 与 `DA3_MODEL_DIR` 提供。后两者在相关脚本导入时要求存在；必须设为真实路径。其他模型/配置沿用 `backends/`、`weights/`、`experiments/`、`workspaces/` 布局。
5. Part 3 runner 保留 `input_binding.json`、来源 hash 和已验证备份 receipt 检查。新的部署必须根据实际恢复文件重建绑定并记录路径变更；不能伪造 receipt 或移除检查。原 SSH 控制器、访问凭据和机器专属绑定不公开。
6. 新建独立实验目录，先验证导入和保存/恢复，再训练。CUDA 扩展缓存与临时目录应归当前用户可写；共享 GPU 只等待资源，不终止他人任务。

Part 1 命令发现（只显示帮助，不会训练）：

```bash
PYTHONPATH=src python -m part1 --help
PYTHONPATH=src python -m part1 train --help
```

Windows PowerShell 可先执行 `$env:PYTHONPATH="src"`，再执行同样的 Python 命令。

## 已知复现缺口

本包没有包含所有第三方修补源、完整 Part 2 原始队列与全部 upstream lockfile。i3dgs 早期 dtype/bootstrap 索引兼容修复在原环境中使用过；公开的 refinement launcher 不能替代完整修补后的原始 repo。重新从上游安装需核对这些修复和输出一致性。完整恢复应使用原备份而不是假设本精选包等价。

18 组 Part 1 重新计算后的完整五阶段逐图文件尚未纳入本公开包；这里只有成员确认的最终数值和收敛统计。没有为补齐表格而插值、猜测或重新绘制这些缺失阶段。

## 第一轮参考图回灌与同掩码对照

先恢复主实验第一轮产物与两个场景的 DA3 深度缓存。两个 GPU 入口均从仓库根目录运行，依赖上文所列的训练环境。将历史绑定与当前恢复文件核对，对路径适配后的源文件重新记录实际 SHA256。运行目录为 `experiments/part3_feedback_20261121` 和 `experiments/part3_matched_mask_20261121`，绑定文件分别命名为 `binding.json` 和 `inputs.json`。[原始回灌绑定](../configs/feedback_historical_binding.json) · [原始同掩码输入](../configs/matched_historical_inputs.json)

```bash
python scripts/feedback.py
for phase in prepare train evaluate compare; do
  python scripts/matched.py "$phase" || break
done
```

同掩码对照依赖前一步保存的 DL3DV 颜色、掩码和场景配置。历史哈希标识原始运行数据，路径适配后的新运行应记录自己的来源绑定。
