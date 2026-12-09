# Result index

[Project guide](../README.md)

CSVs use UTF-8. Higher PSNR and SSIM and lower LPIPS are better. Stored decimal places aid verification and do not establish measurement precision.

| File | Contents and scope |
|---|---|
| [part1_final.csv](part1_final.csv) | Seven scenes and three initializers at 30k. Eighteen team-confirmed remeasurements and three corrected Re10k reevaluations. |
| [part1_team_remeasurement.json](part1_team_remeasurement.json) | Confirmed statistics for 18 runs and 90 stages, without complete stage values. |
| [part1_re10k_convergence.csv](part1_re10k_convergence.csv) | Three methods and five checkpoints on corrected Re10k. |
| [part1_pose.csv](part1_pose.csv) | Pose errors in reference units, not assumed meters or independent ground truth. |
| [part2_baseline.csv](part2_baseline.csv) | Six historical full/sparse runs. Re10k sparse retained five of ten cameras. |
| [part2_refinement_audit.csv](part2_refinement_audit.csv) | Threshold and real-view continuation. Identify both experiment and stage. |
| [part2_keyframe_ablation_20261125.csv](part2_keyframe_ablation_20261125.csv) | Keyframe and view-selection results. |
| [part2_multiseed_20261125.csv](part2_multiseed_20261125.csv) | Repeated sparse-reconstruction results. |
| [part2_ba_only_20261125.csv](part2_ba_only_20261125.csv) | Geometric-only camera optimization ablation. |
| [part2_focal_stability_20261125.csv](part2_focal_stability_20261125.csv) | Focal initialization and locking ablation. |
| [part3_main.csv](part3_main.csv) | Historical seed-0 main cohort with 21 rows and corrected ten-camera Re10k R0. |
| [part3_seed_repeats.csv](part3_seed_repeats.csv) | Two scenes, three seeds, two rounds, and two branches. The 24 rows include main-table seed 0. |
| [part3_selected_R0_20261125.csv](part3_selected_R0_20261125.csv) | Separate quality-selected Re10k cohort. Use its own bound starting map. |
| [part3_development_per_image.csv](part3_development_per_image.csv) | Nine development frames and eleven variants, 99 image comparisons without 3D updates. |
| [part3_development_means.csv](part3_development_means.csv) | Thirty-three diagnostic means, each from three correlated frames. |
| [supplementary_team_trajectory.csv](supplementary_team_trajectory.csv) | Historical teammate trajectories, including older five-camera Re10k. |
| [supplementary_planning.csv](supplementary_planning.csv) | Fixed versus active Round 3 planning with equal pseudo-view counts and one seed. |
| [supplementary_planning_deltas.json](supplementary_planning_deltas.json) | Active-minus-fixed changes. Historical opacity comparisons are descriptive. |
| [part3_feedback.csv](part3_feedback.csv) and [per-image results](part3_feedback_per_image.csv) | Five new first-round runs on two scenes, 167 test-image evaluations, seed 0. |
| [part3_matched_mask.json](part3_matched_mask.json) | DL3DV paired differences and wins across 39 test images. |
| [provenance.json](provenance.json) | Historical source identifiers, hashes, and release transformations. |
| [release_checksums.json](release_checksums.json) | Current release hashes, excluding the checksum file itself. |

Raw PNG pairs, complete checkpoints, and optimizer states remain in recovery backups. Numeric CSV/JSON evidence and frozen-source supplements are retained separately from user-facing documentation.
