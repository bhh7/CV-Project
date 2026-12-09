# Reproduction

[Project guide](../README.md)

## Available scope

The released CSVs and example images support CPU analysis and summary plots. Geometry and input-isolation tests do not require pretrained models. Recomputing original image metrics requires the render/GT pairs retained in recovery backups. Full GPU reruns require upstream CUDA environments, licensed weights, exact image manifests, starting maps, and new provenance bindings. Exact continuation also requires original optimizer states and checkpoints.

The adapted GPU scripts passed syntax checks. They have not been validated end to end on a newly provisioned GPU machine. This selection is not a complete recovery image.

## CPU checks

Use Python 3.11 or later from the repository root.

```bash
python -m pip install -r requirements-analysis.txt
python scripts/verify_release.py
python -m unittest discover -s tests
python scripts/plot_results.py
```

Verification checks cohort sizes, finite metrics, historical seed-0 identity, diagnostic means, Python syntax, JSON, local Markdown links, and file hashes. It does not prove training correctness. Plotting reads released CSVs and fixed examples. Matplotlib or Pillow changes can alter PNG bytes without changing numeric results. Replotting therefore changes release checksums.

## Code entry points

| Entry | Purpose |
|---|---|
| `src/part1/pipeline.py` | Prepare, COLMAP, assemble, train, and summarize. |
| `src/part1/foundation.py` | VGGT and VGGT-Omega inference and geometry export. |
| `src/part1/geometry.py` | COLMAP I/O, camera conventions, and Sim(3). |
| `src/part1/gs_entry.py` | Shared 3DGS entry with explicit splits and full intrinsics. |
| `src/part2/refinement.py` | Keyframe thresholds and real-view continuation. |
| `src/part2/evaluation.py` | Native rendering, aligned cameras, and standardized metrics. |
| `src/part2/keyframes.py` | Training-only quality selection. |
| `src/part3/protocol.py` | Input hashes, train/test isolation, interpolation, and consistency weights. |
| `src/part3/i3dgs_import.py` | Import saved cameras and finest Gaussian leaves. |
| `src/part3/geoquery_adapter.py` | Frozen offline GeoQuery and camera conversion. |
| `scripts/run_part3_server_checked_20261119.py` | Training, generation, evaluation, and recovery checks. |
| `scripts/run_main_controls_20261120.py` | Independent two-round Real-only, Gated, and Direct controls. |
| `scripts/run_re10k_paired_20261120.py` | Corrected ten-camera Re10k and paired sampling. |
| `scripts/run_seed_repeats_20261120.py` | Sampling and generation repeats from fixed R0. |
| `scripts/reference_diagnostic.py` | Nine development targets and 99 diagnostic comparisons. |
| `scripts/geometry_checks.py` | Rectification, reference-depth splatting, visibility, and fusion. |
| `scripts/da3_depth.py` | DA3 depth and scale alignment using estimated sparse poses. |
| `supplements/` | Additional camera ablation and selected-R0 source snapshots. |

Historical dates identify source versions. Deployment paths were adapted. Original source hashes and transformations remain in [provenance](../results/provenance.json).

## Part 2 package and compatible entry points

Reusable Part 2 implementations live in `src/part2/`, alongside Parts 1 and 3. The original seven script filenames remain thin compatibility entries and keep their argument interfaces. The package can be used with `PYTHONPATH=src`.

| Command after `python -m part2` | Implementation |
|---|---|
| `refine` | `refinement.py` for threshold ablation and cumulative real-view refinement |
| `quality` | `quality_runner.py` for the quality-selection cohort |
| `quality-compact` | `compact_runner.py` for compact optimizer exports |
| `evaluate` | `evaluation.py` for native stage evaluation |
| `evaluate-quality` | `quality_evaluation.py` for the quality-selection cohort |
| `select-keyframes` | `keyframes.py` for training-only quality selection |
| `check-exports` | `export_validation.py` for checkpoint/PLY consistency |

```bash
PYTHONPATH=src python -m part2 --help
PYTHONPATH=src python -m part2 refine --help
PYTHONPATH=src python -m part2 evaluate --help
PYTHONPATH=src python -m part2 select-keyframes --help
```

Supply the real backend with `--repo` and explicit experiment paths where required. Keyframe selection also needs OpenCV, evaluation needs the GPU metric environment, and export validation needs PyTorch. The package does not vendor upstream i3dgs.

The implementation bodies were moved without algorithm changes. Their new `__file__` paths identify the package modules in newly recorded source hashes. Record fresh bindings for new runs rather than reusing historical source hashes. No historical metrics or frozen source were modified.

Files in `supplements/part2_*/source/` are immutable experiment snapshots, not the normal package entry points. Some retain original deployment-relative paths and receipt checks and require their historical environment to run. They are preserved for traceability rather than moved into the live package.

## GPU setup and weights

The recorded Part 3 setup used Linux, Python 3.12, PyTorch 2.6, torchvision 0.21, CUDA toolkit 12.4, and an A6000 48GB. Consult [environment metadata](../configs/part3_environment.json), [main configuration](../configs/part3_main.json), and `requirements-gpu-observed-supplement.txt`. The driver-supported CUDA version is not necessarily the compiler toolkit version.

1. Obtain Gaussian Splatting, i3dgs, GeoQuery, DA3, VGGT/VGGT-Omega, and their weights from [upstream sources](../THIRD_PARTY_NOTICES.md). The GeoQuery adapter pins revision `8439c4ffdf87783c9dbc29329c72df77ab13e01d`. Preserve renderer and SSIM source-hash checks.
2. Restore the exact images and manifests. Check file and pixel hashes and train/test separation. Use saved view mappings rather than guessing render/GT pairs by filename sorting.
3. Restore native i3dgs maps, metadata, and cameras. Corrected Re10k needs the actual ten-camera model, not a renamed five-camera checkpoint. The later quality-selected experiment uses its own bound source map.
4. Set `CV_PROJECT_ROOT` to the project root, `RE10K_CORRECTED_MODEL` to the restored corrected model, and `DA3_MODEL_DIR` to the actual DA3 directory. Related scripts require the latter paths at import. Other paths follow the `backends/`, `weights/`, `experiments/`, and `workspaces/` layout.
5. Rebuild `input_binding.json`, source hashes, and verified backup receipts from actual restored files. Do not fabricate receipts or remove provenance checks. Original SSH controllers and credentials are not published.
6. Use a new experiment directory. Validate import and checkpoint restoration before training. Wait for shared GPU resources without stopping other users' jobs.

Discover the Part 1 CLI without training:

```bash
PYTHONPATH=src python -m part1 --help
PYTHONPATH=src python -m part1 train --help
```

In Windows PowerShell, set `$env:PYTHONPATH="src"` before the Python commands.

## Reference feedback and matched support

Restore first-round main artifacts and the DA3 depth caches. Check [historical feedback bindings](../configs/feedback_historical_binding.json) and [matched inputs](../configs/matched_historical_inputs.json) against the recovered data. Record new source hashes after path adaptation. The experiment directories are `experiments/part3_feedback_20261121` and `experiments/part3_matched_mask_20261121`, with `binding.json` and `inputs.json`, respectively.

```bash
python scripts/feedback.py
for phase in prepare train evaluate compare; do
  python scripts/matched.py "$phase" || break
done
```

The matched-support comparison depends on DL3DV colors, masks, and scene configuration saved by feedback. New runs must record their own source bindings.

## Recovery limits

The selection does not include every third-party patch, the complete original Part 2 queue, or all upstream lockfiles. Historical i3dgs dtype and bootstrap-index compatibility fixes must be checked when reinstalling upstream. The refinement launcher does not replace the patched original repository. Eighteen Part 1 runs lack complete five-stage per-image artifacts in this release. Only confirmed final values and convergence statistics are included, without interpolated stages.
