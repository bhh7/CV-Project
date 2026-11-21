"""Run the unchanged official optimizer with explicit split and full pinhole K.

Upstream uses a centered frustum. We add the principal-point offsets to each
camera projection matrix and recompute its world projection. No optimizer,
loss, densification or rasterizer source is changed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import runpy
import sys


def projection_offsets(cx, cy, width, height):
    """NDC offsets for CUDA rasterizer's ndc2Pix=(ndc+1)*size/2 - 0.5.

    Input K uses the COLMAP/OpenCV image coordinate convention. Preserve the
    upstream half-pixel convention for resizing images: cx scales with width.
    """
    return (2.0 * cx + 1.0) / width - 1.0, (2.0 * cy + 1.0) / height - 1.0


def install_adapters():
    from part1.geometry import read_model
    # Initialize scene first: its __init__ imports camera_utils, whose Camera
    # import in turn references scene.cameras. Reversing this order introduces
    # a circular import in the real upstream repository.
    import scene.dataset_readers as readers
    from utils import camera_utils

    original_load = camera_utils.loadCam
    cache = {}

    def load_camera(args, idx, cam_info, *rest, **kwargs):
        camera = original_load(args, idx, cam_info, *rest, **kwargs)
        source = Path(args.source_path).resolve()
        if source not in cache:
            model = read_model(source / "sparse/0")
            cache[source] = {i["name"]: model["cameras"][i["camera_id"]] for i in model["images"].values()}
        intr = cache[source][cam_info.image_name]
        params = intr["params"]
        cx, cy = params[1:3] if intr["model"] == "SIMPLE_PINHOLE" else params[2:4]
        # PIL resizes pixel centers at (u+.5)*scale-.5.
        sx, sy = camera.image_width/intr["width"], camera.image_height/intr["height"]
        cx, cy = (cx+.5)*sx-.5, (cy+.5)*sy-.5
        ox, oy = projection_offsets(cx, cy, camera.image_width, camera.image_height)
        camera.projection_matrix[2, 0] = ox
        camera.projection_matrix[2, 1] = oy
        camera.full_proj_transform = camera.world_view_transform @ camera.projection_matrix
        return camera

    camera_utils.loadCam = load_camera
    original_read = readers.readColmapSceneInfo

    def read_scene(path, images, depths, evaluate, train_test_exp, *args, **kwargs):
        if not evaluate or train_test_exp:
            raise ValueError("Part1 requires --eval and forbids --train_test_exp")
        manifest = json.loads((Path(path) / "manifest.json").read_text(encoding="utf-8"))
        # Read all cameras, then partition using the manifest instead of indices.
        info = original_read(path, images, depths, False, False)
        by_name = {c.image_name: c for c in info.train_cameras}
        if set(by_name) != set(manifest["all"]):
            raise ValueError("3DGS camera list differs from frozen manifest")
        train = [by_name[n]._replace(is_test=False) for n in manifest["train"]]
        test = [by_name[n]._replace(is_test=True) for n in manifest["test"]]
        return info._replace(train_cameras=train, test_cameras=test,
                             nerf_normalization=readers.getNerfppNorm(train))

    readers.sceneLoadTypeCallbacks["Colmap"] = read_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gs-repo", required=True, type=Path)
    parser.add_argument("--script", choices=["train.py", "render.py"], required=True)
    args, forwarded = parser.parse_known_args()
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    gs = args.gs_repo.resolve()
    # Executing by filename does not otherwise retain the installed src package.
    sys.path.insert(0, str(gs))
    install_adapters()
    if "--start_checkpoint" in forwarded:
        # Only the explicitly supplied local optimizer checkpoint needs full
        # unpickling; foundation-model weights continue to use weights_only=True.
        import torch
        checkpoint = Path(forwarded[forwarded.index("--start_checkpoint")+1]).resolve()
        original_torch_load = torch.load

        def load_checkpoint(file, *positional, **kwargs):
            if isinstance(file, (str, Path)) and Path(file).resolve() == checkpoint:
                kwargs.setdefault("weights_only", False)
            return original_torch_load(file, *positional, **kwargs)

        torch.load = load_checkpoint
    sys.argv = [str(gs / args.script), *forwarded]
    runpy.run_path(str(gs / args.script), run_name="__main__")


if __name__ == "__main__":
    main()
