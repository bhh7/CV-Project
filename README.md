# Generative Sparse-View 3D Reconstruction

**AIAA3201 · Project 4 · 实验与实现精选**

状态：2026-11-21。Part 1/2 基线、Part 3 两轮主对照与部分种子复验已完成；参考图融合已完成 DL3DV 和 Waymo 的第一轮回灌评测，以及 DL3DV 的同掩码对照。

我们研究：**从少量、未知相机位姿的图像重建场景后，生成式图像修复能否为 3D Gaussian Splatting 提供有效的新监督？**

本仓库保留核心实现、精简结果和可追溯的实验说明。它是项目的阅读与代码入口；完整数据、权重、训练检查点和服务器恢复备份单独保管。

## 阅读导航

| 想了解什么 | 从这里开始 |
|---|---|
| 三部分任务、方法与结论 | [实验说明](docs/experiments.md) |
| 数据划分、指标与比较边界 | [评测协议](docs/evaluation.md) |
| 如何读代码、重新生成图表与部署 | [复现说明](docs/reproduction.md) |
| 最新回灌实验与报告安排 | [实验结果](docs/next_steps.md) |
| 参考论文与第三方实现 | [相关工作](docs/related_work.md) · [归属说明](THIRD_PARTY_NOTICES.md) |
| 精确数值及来源 | [结果索引](results/README.md) · [来源记录](results/provenance.json) |

## 我们做了什么

```mermaid
flowchart LR
    A[Part 1: COLMAP / VGGT / VGGT-Ω] --> B[共同 3DGS 后端与评测]
    C[Part 2: i3dgs full / sparse] --> D[固定稀疏场景 R0]
    D --> E[仅真实图像继续优化]
    D --> F[生成新视图 → 一致性加权回灌]
    D --> G[生成新视图 → 直接回灌]
    E --> H[相同测试视角比较两轮结果]
    F --> H
    G --> H
    H --> I[参考深度 / 双参考 / 重投影 / gain gate 诊断]
```

| 阶段 | 工作 | 当前证据 |
|---|---|---|
| Part 1 | 三种初始化，共同 3DGS 后端，训练至 30k | 3 个必做场景 + 4 个额外场景，共 21 组最终指标 |
| Part 2 | i3dgs full/sparse 重建、位姿与覆盖诊断 | 6 组历史基线；另附关键帧门槛与真实视图优化审计 |
| Part 3 | real-only / gated / direct，独立连续两轮 | 3 场景 ×（R0 + 3 分支 × 2 轮）= 21 条主结果 |
| 复验 | 固定 R0，改变 Part 3 随机采样/生成种子 | Re10k、Waymo 各 seeds 0/1/2；不代表端到端多次重建 |
| 补充 | 组员的第三轮主动选视角消融 | fixed vs active，未发现一致的三指标收益 |
| 最新诊断 | 外部深度、双参考、纯重投影、相对增益门控 | 9 张 development 图像、99 对比较；**没有更新三维模型** |

## 主要发现

### 1. 初始化的优劣依赖场景

COLMAP 在 DL3DV 与四个额外场景的三项最终指标上领先；修正数据后的 Re10k 则由 VGGT-Ω 领先。Waymo 中 VGGT 的 PSNR/SSIM 较高，而 COLMAP 的 LPIPS 较低。

![Part 1 required scenes](assets/figures/part1_required.png)

PSNR/SSIM 越高越好，LPIPS 越低越好。这里仅画三个必做场景，完整 21 组见 [CSV](results/part1_final.csv)。其中 18 组来自组员确认的统一重评测汇总，3 组 Re10k 来自本地逐图重评测；来源不混淆。

### 2. 继续优化本身解释了大部分 Part 3 改善

必须把生成方案与 **real-only continuation** 比较，不能只展示相对 R0 的提升。下表为第二轮 gated 相对对应 real-only 的差值（seed 0）：

| 场景 | ΔPSNR ↑ | ΔSSIM ↑ | ΔLPIPS ↓ |
|---|---:|---:|---:|
| Re10k-1 | +0.0080 | +0.00155 | +0.00193 |
| Dl3dv-2 | +0.0243 | +0.00194 | +0.00203 |
| Waymo-405841 | +0.0359 | +0.00312 | −0.00084 |

Re10k、DL3DV 存在感知质量与像素指标的取舍；Waymo 三项都有小幅收益。**现有证据不支持“生成回灌普遍优于继续优化”。**

![Part 3 paired comparison](assets/figures/part3_round2.png)

两轮各 2,000 次更新：control 为 2,000 real；gated/direct 为 1,500 real + 500 pseudo。控制了更新次数与共同真实采样位置，但没有匹配真实监督量或生成计算开销。

### 3. 最新诊断指向“生成是否提供了额外信息”

下图统一选每个场景三个预定 development 目标中的**中间一张**，未按指标挑最好案例。

![Development reference diagnostic](assets/figures/development_examples.png)

列：原始渲染 / 当前单参考修复 / DA3 纯重投影 / DA3 gain 门控 / development GT。

这些图只用于分析。Waymo 为 512×344，另外两场景为 256×256；不能拿这里的指标与原分辨率最终测试表直接比较。后续实验将这些策略用于训练，并在独立测试视图上评测。

### 4. 相同像素位置上的监督颜色

在 DL3DV 的相同 45.94% 像素上，纯重投影相对生成修复提高了 0.0374 dB PSNR，LPIPS 降低 0.00468，39 张测试图中有 32 张 LPIPS 改善。扩大重投影覆盖至 95.35% 又提高了 0.0261 dB。Waymo 的两种原始方案在 PSNR 上相差 0.012 dB。两场景均使用 seed 0，固定 R0 和 2,000 次更新。[五组新结果及对照](docs/next_steps.md)

## 目录

```text
docs/         实验、评测、复现、下一步与文献说明
src/part1/    数据准备、初始化、位姿对齐、共同 3DGS 入口
src/part3/    数据协议、i3dgs 导入、GeoQuery 适配、视角评分
scripts/      实际实验脚本的路径适配版，以及图表/验证工具
configs/      已运行主实验的配置快照
results/      CSV/JSON 精简证据，版本与来源说明
assets/       比较图和少量 development 样例
tests/        核心几何与输入隔离检查
```

## 快速查看与检查

Python 3.11+；以下命令不需要 GPU，也不会启动训练：

```bash
python -m pip install -r requirements-analysis.txt
python scripts/verify_release.py
python -m unittest discover -s tests
python scripts/plot_results.py
```

GPU 复现实验还需要独立安装上游仓库、CUDA 扩展、数据与获授权的权重。当前公开包不承诺从空目录一键复现全部历史实验，详细说明见 [复现说明](docs/reproduction.md)。

**版本提醒：**旧重复 Re10k、修正后 279 帧数据、旧 5-camera sparse 模型、新 10-camera 模型分别是不同问题；Part 2 层级渲染与 Part 3 固定叶节点渲染也不同。详见 [评测协议](docs/evaluation.md)。
