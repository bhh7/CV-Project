"""Train-image-only VGGT / VGGT-Omega initialization.

Exports names, original-image intrinsics, OpenCV world-to-camera matrices,
and a bounded colored point cloud. No test directory, GT poses, or automatic
frame subsampling is used. Third-party model packages are imported only by
the selected backend; install them from the official repositories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def omega_image_transform(width, height, output_width, output_height, resolution=416,
                          mode="balanced"):
    """Return original->network pixel transform and valid content bounds.

    Mirrors the official Omega loader's aspect-ratio crop, patch-rounded
    resize, and common-size central padding. Intrinsics use the same pixel
    coordinate convention as the upstream demo (no extra half-pixel offset).
    """
    import numpy as np

    crop_width, crop_height = width, height
    left, top = 0, 0
    ratio = height / width
    if ratio < 0.5:
        crop_width = min(width, max(1, int(round(height / 0.5))))
        left = max((width - crop_width) // 2, 0)
    elif ratio > 2.0:
        crop_height = min(height, max(1, int(round(width * 2.0))))
        top = max((height - crop_height) // 2, 0)
    ratio = crop_height / crop_width
    if mode == "balanced":
        token_count = (resolution // 16) ** 2
        w_patches = np.sqrt(token_count / ratio)
        h_patches = token_count / w_patches
        target_width = max(1, int(np.round(w_patches))) * 16
        target_height = max(1, int(np.round(h_patches))) * 16
    elif mode == "max_size":
        nearest_patch = lambda value: max(16, int(np.round(value / 16)) * 16)
        if ratio >= 1:
            target_height, target_width = resolution, nearest_patch(resolution / ratio)
        else:
            target_height, target_width = nearest_patch(resolution * ratio), resolution
    else:
        raise ValueError("Omega resize mode must be balanced or max_size")
    if target_width > output_width or target_height > output_height:
        raise ValueError("Omega loader geometry changed: expected image exceeds tensor bounds")
    pad_left = (output_width - target_width) // 2
    pad_top = (output_height - target_height) // 2
    sx, sy = target_width / crop_width, target_height / crop_height
    transform = np.array([[sx, 0, pad_left - left * sx],
                          [0, sy, pad_top - top * sy], [0, 0, 1]], dtype=np.float64)
    bounds = (pad_left, pad_top, pad_left + target_width, pad_top + target_height)
    return transform, bounds


def sample_depth_points(depth, confidence, rgb, w2c, intrinsics, content_bounds,
                        max_points=100000, confidence_percentile=50.0, seed=0):
    """Unproject valid, confident depth pixels with bounded output memory.

    Confidence is filtered per image by percentile; its absolute scale is
    model-specific. A seeded reservoir retains a uniform sample of all
    accepted pixels without constructing a dense NxHxWx3 world point map.
    Padding and cropped-away image regions contribute no points.
    """
    import numpy as np

    if max_points <= 0 or not 0 <= confidence_percentile <= 100:
        raise ValueError("max_points must be positive; confidence_percentile must be in [0,100]")
    depth, confidence, rgb = map(np.asarray, (depth, confidence, rgb))
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 3 or not len(depth):
        raise ValueError("Depth must have shape NxHxW or NxHxWx1 with N > 0")
    if confidence.shape != depth.shape:
        raise ValueError(f"Depth/confidence shapes differ: {depth.shape}, {confidence.shape}")
    if rgb.shape != depth.shape + (3,):
        raise ValueError(f"RGB shape {rgb.shape} does not match depth {depth.shape}")
    if np.shape(w2c) != (len(depth), 4, 4) or np.shape(intrinsics) != (len(depth), 3, 3):
        raise ValueError("Depth frames and camera arrays must have equal counts")
    if len(content_bounds) != len(depth):
        raise ValueError("Depth frames and content bounds must have equal counts")
    rng = np.random.default_rng(seed)
    candidates = []
    priorities = []
    colors = []
    candidate_count = 0
    for frame, (d, conf, image) in enumerate(zip(depth, confidence, rgb)):
        x0, y0, x1, y1 = content_bounds[frame]
        valid = np.isfinite(d) & (d > 0) & np.isfinite(conf)
        rows, cols = np.indices(d.shape)
        valid &= (cols >= x0) & (cols < x1) & (rows >= y0) & (rows < y1)
        if not np.any(valid):
            raise ValueError(f"No finite positive depth in frame {frame}")
        threshold = np.percentile(conf[valid], confidence_percentile)
        valid &= conf >= threshold
        rows, cols = np.nonzero(valid)
        candidate_count += len(rows)
        # Independent random priorities implement reservoir sampling, keeping
        # at most max_points candidates after each frame.
        scores = rng.random(len(rows))
        if len(rows) > max_points:
            selected = np.argpartition(scores, -max_points)[-max_points:]
            rows, cols, scores = rows[selected], cols[selected], scores[selected]
        z = d[rows, cols].astype(np.float64)
        # Both official demos unproject integer pixel indices with np.arange;
        # adding 0.5 here would shift the cloud relative to their predicted K.
        pixels = np.stack([cols, rows, np.ones_like(cols)], axis=-1)
        camera_points = (pixels @ np.linalg.inv(intrinsics[frame]).T) * z[:, None]
        rotation, translation = w2c[frame, :3, :3], w2c[frame, :3, 3]
        world_points = (camera_points - translation) @ rotation
        finite = np.isfinite(world_points).all(axis=-1)
        finite &= (np.abs(world_points) <= np.finfo(np.float32).max).all(axis=-1)
        candidates.append(world_points[finite])
        colors.append(image[rows, cols][finite])
        priorities.append(scores[finite])
        merged_scores = np.concatenate(priorities)
        merged_points = np.concatenate(candidates)
        merged_colors = np.concatenate(colors)
        if len(merged_scores) > max_points:
            selected = np.argpartition(merged_scores, -max_points)[-max_points:]
            merged_scores = merged_scores[selected]
            merged_points = merged_points[selected]
            merged_colors = merged_colors[selected]
        priorities, candidates, colors = [merged_scores], [merged_points], [merged_colors]
    if not candidates or not len(candidates[0]):
        raise ValueError("Initialization produced no finite scene points")
    return candidates[0].astype(np.float32), colors[0].astype(np.uint8), candidate_count


def _run_vggt(model, images, decode_camera):
    """Keep transformer AMP and float32 prediction heads explicitly separate.

    This follows the pinned official demo's camera/depth-only path. Explicit
    conversion also handles backbones whose cached outputs remain fp16/bf16;
    the pinned camera and DPT heads do not cast their inputs themselves.
    """
    import torch

    device_type = images.device.type
    dtype = torch.bfloat16 if device_type == "cpu" or torch.cuda.is_bf16_supported() else torch.float16
    with torch.autocast(device_type=device_type, dtype=dtype):
        tokens, patch_start = model.aggregator(images[None])
    tokens = [token.float() if token is not None else None for token in tokens]
    with torch.autocast(device_type=device_type, enabled=False):
        pose = model.camera_head(tokens)[-1]
        extrinsic, intrinsic = decode_camera(pose, images.shape[-2:])
        depth, confidence = model.depth_head(tokens, images=images[None].float(),
                                              patch_start_idx=patch_start)
    return extrinsic, intrinsic, depth, confidence


def _run_omega(model, images, decode_camera):
    """Omega takes Nx3xHxW input and returns outputs with a scene batch axis."""
    predictions = model(images)
    if not isinstance(predictions, dict):
        raise ValueError("Omega must return the official predictions dictionary")
    required = {"pose_enc", "images", "depth", "depth_conf"}
    if not required.issubset(predictions):
        raise ValueError(f"Omega predictions missing keys: {sorted(required - set(predictions))}")
    if len(predictions["images"].shape) != 5 or predictions["images"].shape[:2] != (1, len(images)):
        raise ValueError("Omega predictions must preserve the complete single-scene image batch")
    extrinsic, intrinsic = decode_camera(predictions["pose_enc"], predictions["images"].shape[-2:])
    return extrinsic, intrinsic, predictions["depth"], predictions["depth_conf"]


def _weights_directory(args):
    """Keep downloaded model artifacts in a user-selected/cache directory."""
    explicit = getattr(args, "weights_dir", None) or os.environ.get("PART1_WEIGHTS_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").expanduser()
    return (cache / "aiaa3201" / "weights").resolve()


def _checkpoint(args):
    if args.checkpoint:
        path = Path(args.checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path, "local checkpoint"
    source = getattr(args, "weight_source", "auto")
    if source not in {"auto", "modelscope", "huggingface"}:
        raise ValueError("weight_source must be auto, modelscope or huggingface")
    resolution = getattr(args, "omega_resolution", 416)
    if source == "auto":
        if args.method == "vggt":
            source = "huggingface"
        elif resolution == 416:
            source = "modelscope"
        else:
            raise ValueError(
                "Automatic Omega weights use the ModelScope 416 reproduction checkpoint. "
                "For 512, supply a local 512 checkpoint or explicitly choose "
                "--weight-source huggingface --omega-resolution 512."
            )
    if source == "modelscope":
        if args.method != "omega" or resolution != 416:
            raise ValueError(
                "The ModelScope backend supplies only Omega's 416 reproduction checkpoint. "
                "Use a matching local checkpoint or choose --weight-source huggingface "
                "for VGGT/Omega 512."
            )
        from . import modelscope_weights

        directory = _weights_directory(args)
        modelscope_weights.ensure_license(directory)
        path = modelscope_weights.download(directory / modelscope_weights.FILENAME)
        return path, (f"modelscope:{modelscope_weights.MODEL_ID}@{modelscope_weights.REVISION}/"
                      f"{modelscope_weights.FILENAME}")

    repo = "facebook/VGGT-1B" if args.method == "vggt" else "facebook/VGGT-Omega"
    if args.method == "vggt":
        filename = "model.pt"
    else:
        if resolution not in {416, 512}:
            raise ValueError("Published Omega downloads require resolution 416 or 512; supply a local checkpoint for other settings")
        filename = ("vggt_omega_1b_512.pt" if resolution == 512
                    else "vggt_omega_1b_416_reproduce.pt")
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(repo_id=repo, filename=filename,
                               cache_dir=str(_weights_directory(args) / "huggingface"))
    except Exception as exc:
        raise RuntimeError(
            f"Cannot download {repo}/{filename}. For Omega, request access at "
            "https://huggingface.co/facebook/VGGT-Omega and authenticate with "
            "an authorized Hugging Face token, or pass --checkpoint. "
            f"Download error type: {type(exc).__name__}"
        ) from None
    return Path(path), f"{repo}/{filename}"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(args):
    import numpy as np
    import torch
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("VGGT/Omega initialization requires a CUDA GPU; use the Colab notebook.")
    image_dir = Path(args.images).expanduser().resolve()
    if not image_dir.is_dir():
        raise FileNotFoundError(f"TRAIN-only image directory not found: {image_dir}")
    paths = sorted((p for p in image_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES), key=lambda p: p.name)
    if len(paths) < 2:
        raise ValueError("At least two TRAIN images are needed; pass the prepared train-only directory")
    names = [p.name for p in paths]
    image_sizes = []
    image_hashes = {}
    for path in paths:
        with Image.open(path) as image:
            image_sizes.append(image.size)
        image_hashes[path.name] = _sha256(path)
    output = Path(args.output).expanduser().resolve()
    if output.suffix != ".npz":
        raise ValueError("--output must end in .npz")
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError(f"Output already exists; choose a new experiment path: {output}")
    checkpoint, checkpoint_source = _checkpoint(args)
    checkpoint_hash = _sha256(checkpoint)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    # Peak memory includes model allocation, inputs and inference buffers.
    torch.cuda.reset_peak_memory_stats()
    stages = {}
    torch.cuda.synchronize()
    started = time.perf_counter()
    stage_start = started
    if args.method == "vggt":
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images_square
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        model = VGGT()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        # Keep the checkpoint unchanged; only skip unused point/track heads
        # during forward, as in the official demo_colmap.run_VGGT function.
    else:
        from vggt_omega.models import VGGTOmega
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera

        model = VGGTOmega()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.eval().to("cuda")
    torch.cuda.synchronize()
    stages["model_load_seconds"] = time.perf_counter() - stage_start
    stage_start = time.perf_counter()
    if args.method == "vggt":
        images, original_coords = load_and_preprocess_images_square([str(p) for p in paths], 518)
        transforms = []
        bounds = []
        for coords in original_coords.numpy():
            x0, y0, x1, y1, width, height = coords
            transforms.append(np.array([[(x1-x0)/width, 0, x0],
                                        [0, (y1-y0)/height, y0], [0, 0, 1]]))
            bounds.append((x0, y0, x1, y1))
    else:
        images = load_and_preprocess_images([str(p) for p in paths],
                                           mode=args.omega_resize_mode,
                                           image_resolution=args.omega_resolution)
        transforms, bounds = [], []
        for width, height in image_sizes:
            transform, content = omega_image_transform(width, height, images.shape[-1],
                                                       images.shape[-2], args.omega_resolution,
                                                       args.omega_resize_mode)
            transforms.append(transform)
            bounds.append(content)
    network_rgb = (images.permute(0, 2, 3, 1).numpy() * 255).clip(0, 255).round().astype(np.uint8)
    images = images.to("cuda")
    torch.cuda.synchronize()
    stages["preprocess_seconds"] = time.perf_counter() - stage_start
    stage_start = time.perf_counter()
    with torch.inference_mode():
        if args.method == "vggt":
            extrinsic, intrinsic, depth, confidence = _run_vggt(model, images, pose_encoding_to_extri_intri)
        else:
            extrinsic, intrinsic, depth, confidence = _run_omega(model, images, encoding_to_camera)
    torch.cuda.synchronize()
    stages["inference_seconds"] = time.perf_counter() - stage_start
    stage_start = time.perf_counter()
    extrinsic = extrinsic.detach().float().cpu().numpy()[0]
    network_intrinsics = intrinsic.detach().float().cpu().numpy()[0]
    depth = depth.detach().float().cpu().numpy()[0]
    confidence = confidence.detach().float().cpu().numpy()[0]
    n_images = len(paths)
    if extrinsic.shape != (n_images, 3, 4) or network_intrinsics.shape != (n_images, 3, 3):
        raise ValueError("Upstream output changed or some TRAIN cameras are missing")
    if not np.isfinite(extrinsic).all() or not np.isfinite(network_intrinsics).all():
        raise ValueError("Predicted cameras contain NaN or infinity")
    w2c = np.broadcast_to(np.eye(4), (n_images, 4, 4)).copy()
    w2c[:, :3, :] = extrinsic
    if not np.allclose(w2c[:, :3, :3] @ w2c[:, :3, :3].transpose(0, 2, 1),
                       np.eye(3), atol=1e-3):
        raise ValueError("Predicted camera rotations are not orthogonal")
    original_intrinsics = np.linalg.inv(np.stack(transforms)) @ network_intrinsics
    if (original_intrinsics[:, [0, 1], [0, 1]] <= 0).any():
        raise ValueError("Predicted focal lengths must be positive")
    points, colors, candidate_count = sample_depth_points(
        depth, confidence, network_rgb, w2c, network_intrinsics, bounds,
        max_points=args.max_points, confidence_percentile=args.confidence_percentile, seed=args.seed)
    stages["postprocess_seconds"] = time.perf_counter() - stage_start
    init_seconds = sum(stages.values())
    metadata = {
        "method": args.method,
        "checkpoint_source": checkpoint_source,
        "checkpoint_sha256": checkpoint_hash,
        "frame_count": n_images,
        "frame_subsampling": False,
        "image_sha256": image_hashes,
        "names": names,
        "image_sizes_wh": image_sizes,
        "network_size_hw": list(images.shape[-2:]),
        "original_to_network_pixel_transforms": np.stack(transforms).tolist(),
        "network_content_bounds_xyxy": [list(map(float, item)) for item in bounds],
        "confidence_percentile": args.confidence_percentile,
        "point_candidates": candidate_count,
        "point_count": len(points),
        "seed": args.seed,
        "initialization_seconds": init_seconds,
        "timing_scope": "model load + preprocessing + synchronized forward + postprocessing; excludes checkpoint download/hash and disk export",
        **stages,
        "peak_gpu_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
        "peak_gpu_reserved_gb": torch.cuda.max_memory_reserved() / 2**30,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": sys.version,
        "platform": platform.platform(),
        "coordinate_convention": "OpenCV world-to-camera, x right, y down, z forward; K in ORIGINAL input-image pixels",
        "omega_resolution": args.omega_resolution if args.method == "omega" else None,
        "omega_resize_mode": args.omega_resize_mode if args.method == "omega" else None,
        "protocol": "Only files in the supplied TRAIN directory are read; no GT poses or test-image inputs",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, names=np.asarray(names), w2c=w2c, intrinsics=original_intrinsics,
                        points=points, colors=colors,
                        image_sizes=np.asarray(image_sizes, dtype=np.int32),
                        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)))
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    print(f"{args.method}: {n_images} cameras, {len(points)} points, initialization {init_seconds:.2f}s")
    print(f"Saved {output} and {output.with_suffix('.json')}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("vggt", "omega"))
    parser.add_argument("--images", required=True, help="Prepared TRAIN-only images directory")
    parser.add_argument("--output", required=True, help="New NPZ output path")
    parser.add_argument("--checkpoint", help="Local official state_dict checkpoint; takes priority over weight-source selection")
    parser.add_argument("--weight-source", choices=("auto", "modelscope", "huggingface"), default="auto",
                        help="auto uses ModelScope for Omega 416 and Hugging Face for VGGT; Omega 512 requires an explicit source/local checkpoint")
    parser.add_argument("--weights-dir", type=Path,
                        help="Downloaded weights directory; defaults to PART1_WEIGHTS_DIR or XDG_CACHE_HOME/aiaa3201/weights")
    parser.add_argument("--max-points", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confidence-percentile", type=float, default=50.0)
    parser.add_argument("--omega-resolution", type=int, default=416,
                        help="416 for reproduction benchmark checkpoint; 512 for original in-the-wild checkpoint")
    parser.add_argument("--omega-resize-mode", choices=("balanced", "max_size"), default="balanced")
    args = parser.parse_args()
    if args.max_points <= 0 or not 0 <= args.confidence_percentile <= 100:
        parser.error("max-points must be positive and confidence-percentile must be in [0,100]")
    if args.omega_resolution <= 0 or args.omega_resolution % 16:
        parser.error("omega-resolution must be a positive multiple of 16")
    try:
        run(args)
    except Exception as exc:
        if "out of memory" in str(exc).lower():
            raise RuntimeError(
                "GPU memory exhausted. All TRAIN frames are kept deliberately. Use a larger GPU "
                "for the dense benchmark; do not silently split or subsample frames, which changes "
                "the experiment. A reduced-frame run must be labeled as a separate pilot."
            ) from exc
        raise


if __name__ == "__main__":
    main()
