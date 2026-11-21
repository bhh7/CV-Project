# Attribution and reuse

This is a course research project integrating upstream methods. The repository does **not** grant a blanket license over external code, model weights, or datasets.

| Dependency / data | Source |
|---|---|
| COLMAP and model file format | https://github.com/colmap/colmap |
| Gaussian Splatting, rasterizer, SSIM/LPIPS implementations | https://github.com/graphdeco-inria/gaussian-splatting |
| i3dgs | https://github.com/graphdeco-inria/i3dgs |
| VGGT / VGGT-Ω | https://github.com/facebookresearch/vggt · https://github.com/facebookresearch/vggt-omega |
| GeoQuery | https://github.com/Xiaoc7/GeoQuery |
| Depth Anything 3 | https://github.com/ByteDance-Seed/Depth-Anything-3 |
| MegaLoc | https://github.com/gmberton/MegaLoc |
| LPIPS | https://github.com/richzhang/PerceptualSimilarity |
| RealEstate10K | https://google.github.io/realestate10k/ |
| Waymo Open Dataset | https://waymo.com/open/ |
| DL3DV | https://dl3dv-10k.github.io/DL3DV-10K/ |
| Tanks and Temples | https://www.tanksandtemples.org/ |
| Mip-NeRF 360 | https://jonbarron.info/mipnerf360/ |

Upstream backends, pretrained weights, and complete datasets are not vendored. Obtain them through their official distribution and comply with their separate terms. Core wrappers preserve algorithm attribution in their docstrings. No new MIT/Apache license is imposed on upstream works.

The small development illustrations are experimental reconstructions and corresponding reference frames from the course benchmark sources. They illustrate evaluation only; dataset ownership and applicable dataset terms remain with their respective owners. This selection is not a dataset redistribution package.

The supplementary planning and earlier trajectory results were supplied by the project teammate. They are kept in a separate historical cohort with their original numeric results.
