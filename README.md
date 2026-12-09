# Generative Sparse-View 3D Reconstruction

AIAA3201 Project 4 compares geometry initialization, unposed sparse reconstruction, and generative view completion.

## Methods and results

| Part | Method | Released evidence |
|---|---|---|
| 1 | COLMAP, VGGT, and VGGT-Omega initialization followed by a shared 30k-step 3DGS backend | 21 runs across three required and four additional scenes |
| 2 | Independent full/sparse i3dgs mapping, keyframe selection, and camera-estimation ablations | Baselines, coverage diagnostics, quality selection, and repeated camera ablations |
| 3 | Two rounds of frozen GeoQuery restoration and 3DGS refinement | Real-only, Direct, and Gated controls, seed repeats, and reference-reprojection ablations |

COLMAP leads all three rendering metrics on DL3DV and the four optional dense scenes. VGGT-Omega leads on corrected Re10k. On Waymo, VGGT leads PSNR and SSIM while COLMAP leads LPIPS.

![Dense initialization results](assets/figures/part1_required.png)

Continued optimization on real images explains most Part 3 gains. Each round uses 2,000 updates. Real-only uses 2,000 real-image updates, while Direct and Gated use 1,500 real-image and 500 pseudo-view updates. Total steps are matched, but real-image exposure and diffusion cost differ. Generated supervision does not consistently improve every metric.

![Part 3 paired results](assets/figures/part3_round2.png)

The historical main Re10k cohort and the later quality-selected starting map are separate experiments. The latter is recorded in `results/part3_selected_R0_20261125.csv` and its matching supplement. Do not combine their absolute scores or seed repeats. On DL3DV, a single-round comparison at identical 45.94% pixel support gives reprojection 0.0374 dB higher PSNR and 0.00468 lower LPIPS than restored targets, with lower LPIPS on 32 of 39 test images.

## Run the CPU checks

Use Python 3.11 or later from the repository root.

```bash
python -m pip install -r requirements-analysis.txt
python scripts/verify_release.py
python -m unittest discover -s tests
python scripts/plot_results.py
```

These commands validate the release and regenerate summary plots. They do not train models or require GPU weights. Plotting may change image bytes across library versions.

## Run the reconstruction code

The GPU experiments require Linux, upstream CUDA extensions, benchmark images, and separately obtained pretrained weights. The recorded Part 3 environment used Python 3.12, PyTorch 2.6, torchvision 0.21, CUDA toolkit 12.4, and an A6000 48GB. See `requirements-gpu-observed-supplement.txt` and `configs/part3_environment.json` for observed dependencies.

```bash
export PYTHONPATH=src
export CV_PROJECT_ROOT="$PWD"
python -m part1 --help
python -m part1 prepare --help
python -m part1 train --help
python -m part2 --help
python -m part2 refine --help
python -m part2 select-keyframes --help
```

Part 1 exposes `prepare`, `colmap`, `assemble`, `train`, and `summarize`. Part 2 is implemented in `src/part2/` and exposes `refine`, `quality`, `quality-compact`, `evaluate`, `evaluate-quality`, `select-keyframes`, and `check-exports`. Existing `scripts/` paths remain compatible entry points. Version-bound ablation controllers and frozen source remain under `supplements/` as historical evidence. For Parts 2 and 3, restore the exact input manifests and scene models before running the entries described in [Reproduction](docs/reproduction.md). Set `RE10K_CORRECTED_MODEL` and `DA3_MODEL_DIR` to the actual restored paths where required. Keep new experiments in separate directories.

## Weights and data

Obtain COLMAP, Gaussian Splatting, i3dgs, VGGT/VGGT-Omega, GeoQuery, and Depth Anything 3 from the sources in [Third-party notices](THIRD_PARTY_NOTICES.md). Respect each source's access and license terms. The selected VGGT-Omega checkpoint is distributed through [ModelScope](https://www.modelscope.cn/models/facebook/VGGT-Omega). The GeoQuery adapter pins revision `8439c4ffdf87783c9dbc29329c72df77ab13e01d`.

Datasets, pretrained weights, raw render/GT pairs, and recoverable training checkpoints are not bundled. This repository supports CPU analysis and provides GPU implementation entry points. It does not provide a fully self-contained rerun from an empty machine.

## Repository layout

| Path | Contents |
|---|---|
| `src/part1/` | Data preparation, initialization, camera alignment, and the shared 3DGS entry |
| `src/part2/` | i3dgs runners, keyframe selection, evaluation, and export validation |
| `src/part3/` | Input protocol, i3dgs import, GeoQuery adapter, and view planning |
| `scripts/` | Reconstruction, evaluation, plotting, and integrity tools |
| `configs/` | Recorded experiment and environment configurations |
| `results/` | Numeric results, source provenance, and checksums |
| `supplements/` | Machine-readable experiment records and version-bound source |
| `assets/` | Figures, selected development images, and historical videos |
| `tests/` | Geometry and input-isolation tests |

Retained documentation is limited to this guide, the [Reproduction instructions](docs/reproduction.md), the [Evaluation protocol](docs/evaluation.md), the [Result index](results/README.md), and [Third-party notices](THIRD_PARTY_NOTICES.md).

## Final presentation video

[![Watch the project presentation](assets/figures/final_showcase_preview.png)](assets/videos/final_showcase/Final_Presentation.mp4)

[Download the final MP4](assets/videos/final_showcase/Final_Presentation.mp4). The four-minute presentation connects Tasks A, B, and C through reconstruction images, animated charts, and comparison videos, with English narration.

## Earlier videos and evaluation scope

[Historical videos.zip](assets/videos/historical_20261118/videos.zip) contains three comparison videos for Canvas submission. Its [manifest](assets/videos/historical_20261118/manifest.json) identifies the historical models. These videos predate the final controls and are not visual evidence for later experiments.

The corrected Re10k source has 279 unique RGB frames and a course-derived 244/35 split. The official RealEstate10K split is sequence-level. Development diagnostics, historical five-camera maps, corrected ten-camera maps, and the later quality-selected cohort remain separately identified. See the evaluation protocol before comparing scores.
