# Evaluation protocol

[Project guide](../README.md)

## Data isolation

Freeze ordered train, sparse, and test lists. Check file SHA256 and decoded-RGB SHA256 to detect identical images under different names. Test cameras are used only for evaluation. Fit one global Sim(3) to corresponding saved training-camera centers. Do not optimize poses or colors separately for test views.

The corrected Re10k source contains 279 unique images. Its 244/35 split is course-derived. The original duplicate-containing version is excluded from the current Part 1 table. Optional scenes follow their frozen manifests.

## Image metrics

| Metric | Definition |
|---|---|
| PSNR | RGB in [0,1]. Convert each image's MSE to dB, then average image scores. |
| SSIM | Standard 3DGS implementation with an 11-pixel Gaussian window, sigma 1.5, and zero-padding 5. |
| LPIPS | VGG16 ImageNet1K V1 and VGG v0.1 calibration weights. Explicitly apply `2*x-1` and use `normalize=False` where supported. |
| Precision | float32 with AMP and TF32 disabled during metric evaluation. |
| Images | Saved RGB8 at the original test resolution, full RGB without cropping, masking, resizing, or color correction. |

Old Part 1 LPIPS values computed by feeding [0,1] inputs directly are incompatible with this convention. Current tables use corrected values. DA3 diagnostic inference used BF16, while saved depth and subsequent evaluation used float32. The entire inference chain was not float32.

## Comparison boundaries

| Cohorts | Reason to keep them separate |
|---|---|
| Original and corrected Re10k | Different content and leakage status. |
| Five-camera and ten-camera Re10k | Different retained observations, estimated cameras, and evaluation alignment. |
| Native Part 2 and Part 3 R0 | Hierarchical LOD rendering versus a fixed finest-leaf representation. |
| Development and final test | Different image lists and diagnostic resolutions. |
| Historical teammate Round 3 and current controls | Different Re10k starting maps. |
| Gated and Real-only compute | Equal update counts do not match real-image exposure or diffusion cost. |

The earlier corrected Re10k native result is approximately 15.821/.57789/.27748, while its converted Part 3 R0 is 15.476/.56699/.28049. This difference reflects conversion, not an optimization gain. The later quality-selected cohort has separate inputs and results in `part3_selected_R0_20261125.csv`.

## Pose, coverage, and timing

ATE measures alignment error over saved training keyframes, not every supplied input. Its reference units are not established as meters. Re10k reference cameras are author estimates rather than sensor ground truth. Coverage defined by `alpha > .95` is an opacity proxy and does not establish geometric completeness.

Wall-clock measurements on the shared GPU depend on other workloads. They are not a controlled speed benchmark. Comparisons should identify input and retained-camera counts, Gaussian counts, optimization steps, generation calls, resolution, and timing boundaries.

## Provenance

[provenance.json](../results/provenance.json) binds historical sources and published transformations. Eighteen Part 1 final rows come from the team's confirmed remeasurement summary. Complete raw data for all 90 stages are not included. The three corrected Re10k runs have separate local reevaluation records.

Published CSVs support summary plots. Recomputing image metrics also requires original render/GT pairs, manifests, camera mappings, fixed weights, and the evaluation environment retained in recovery backups.
