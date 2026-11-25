"""Frozen sparse inputs and training-only view-generation geometry.

This module does not train, render, write files, or read test cameras. Reference
COLMAP files are hashed for provenance only; they must stay outside training.
All camera transforms use OpenCV world-to-camera matrices and camera-Z depth.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import io
import os
from pathlib import Path
import re
import stat
import struct

import numpy as np


_SHA = re.compile(r"[0-9a-f]{64}\Z")
_SCENE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}\Z")
_IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,150}\.(?:png|jpg|jpeg)\Z", re.I)
PIXEL_HASH_DEFINITION = "SHA256(b'RGB8\\0' + uint32_le(width,height) + RGB8 row-major bytes); no EXIF transform"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _names(value, label):
    _require(isinstance(value, list) and value, f"{label} must be a nonempty ordered list")
    _require(all(isinstance(n, str) and _IMAGE.fullmatch(n) and ".." not in n
                 for n in value), f"Unsafe image name in {label}")
    _require(len(value) == len(set(value)), f"Duplicate image names in {label}")
    _require(len({n.casefold() for n in value}) == len(value), f"Case-ambiguous names in {label}")
    return list(value)


def _stable_bytes(path):
    """Read one regular file, including an explicitly selected image symlink."""
    path = Path(path)
    keys = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    path_before = path.stat()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        _require(stat.S_ISREG(before.st_mode), f"Expected a regular file: {path}")
        payload = stream.read()
        after = os.fstat(stream.fileno())
    # On Windows, stat() and fstat() may expose different ctime timestamp
    # precision for freshly created files. Compare each API to itself, and
    # reopen the named path to detect replacement without conflating the APIs.
    with path.open("rb") as stream:
        reopened = os.fstat(stream.fileno())
    path_after = path.stat()
    _require(all(getattr(before, k) == getattr(after, k) == getattr(reopened, k) for k in keys)
             and all(getattr(path_before, k) == getattr(path_after, k) for k in keys),
             f"File changed while auditing: {path}")
    return payload


def build_protocol(scene_name, manifest: dict, image_dir: Path, reference_dir: Path,
                   stride: int) -> dict:
    """Audit RGB bytes and freeze ``full``, ``full[::stride]`` and original test.

    A bad source is rejected rather than deduplicated or silently resplit. Test
    RGBs are read only to verify isolation; no test image/camera is returned as
    a training input. The returned metadata is JSON serializable and no input
    file or manifest is modified. Existing image symlinks may be read, allowing
    the approved read-only course dataset layout.
    """
    from PIL import Image

    _require(isinstance(scene_name, str) and _SCENE.fullmatch(scene_name), "Unsafe scene identity")
    _require(isinstance(manifest, dict), "An explicit source manifest is required")
    _require(type(stride) is int and stride >= 1, "Stride must be a positive integer")
    full, test = _names(manifest.get("train"), "train"), _names(manifest.get("test"), "test")
    _require(set(full).isdisjoint(test), "Training and test names overlap")
    all_names = _names(manifest.get("all", full + test), "all")
    _require(set(all_names) == set(full) | set(test), "All names must equal the train/test union")
    expected = manifest.get("sha256")
    _require(isinstance(expected, dict) and all(isinstance(expected.get(n), str)
             and _SHA.fullmatch(expected[n]) for n in all_names), "Every image needs an expected SHA256")
    expected_pixels = manifest.get("pixel_sha256")
    if expected_pixels is not None:
        _require(isinstance(expected_pixels, dict) and all(isinstance(expected_pixels.get(n), str)
                 and _SHA.fullmatch(expected_pixels[n]) for n in all_names), "Malformed expected RGB SHA256")
    image_dir, reference_dir = Path(image_dir), Path(reference_dir)
    _require(image_dir.is_dir() and reference_dir.is_dir(), "Image and reference directories must exist")
    file_hashes, pixel_hashes, dimensions, byte_sizes = {}, {}, {}, {}
    for name in all_names:
        payload = _stable_bytes(image_dir / name)
        file_hashes[name] = hashlib.sha256(payload).hexdigest()
        _require(file_hashes[name] == expected[name], f"Image SHA256 mismatch: {name}")
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
            _require(image.mode == "RGB", f"Expected original full RGB image: {name}")
            width, height = image.size
            pixels = image.tobytes()
        pixel_hashes[name] = hashlib.sha256(b"RGB8\0" + struct.pack("<II", width, height) + pixels).hexdigest()
        if expected_pixels is not None:
            _require(pixel_hashes[name] == expected_pixels[name], f"Decoded RGB SHA256 mismatch: {name}")
        dimensions[name] = {"width": width, "height": height}
        byte_sizes[name] = len(payload)
    _require({file_hashes[n] for n in full}.isdisjoint(file_hashes[n] for n in test),
             "Training and test file SHA256 overlap")
    _require({pixel_hashes[n] for n in full}.isdisjoint(pixel_hashes[n] for n in test),
             "Training and test decoded RGB content overlap")
    if scene_name.lower().startswith("re10k"):
        _require(len(set(pixel_hashes.values())) == len(all_names),
                 "Re10k requires the verified unique official-source frames; duplicate RGB found")
    reference_hashes = {}
    reference_names = ("cameras", "images", "points3D")
    formats = [suffix for suffix in ("txt", "bin")
               if all((reference_dir / f"{name}.{suffix}").is_file() for name in reference_names)]
    _require(formats, "A complete COLMAP reference TXT or BIN triplet is required")
    for suffix in formats:
        for stem in reference_names:
            name = f"{stem}.{suffix}"
            reference_hashes[name] = hashlib.sha256(_stable_bytes(reference_dir / name)).hexdigest()
    expected_reference = manifest.get("reference_sha256")
    if expected_reference is not None:
        _require(isinstance(expected_reference, dict) and expected_reference
                 and all(name in reference_hashes and isinstance(value, str) and _SHA.fullmatch(value)
                         and reference_hashes[name] == value for name, value in expected_reference.items()),
                 "Reference SHA256 differs from the source manifest")
    sparse = full[::stride]
    return {
        "schema": 1, "scene": scene_name, "status": "audited_frozen_protocol",
        "all": all_names, "full": full, "train": full, "sparse": sparse, "test": test,
        "stride": stride, "offset": 0,
        "split_policy": "Preserve original train/test order; sparse=train[::stride]; no deduplication or resplitting",
        "sha256": file_hashes, "pixel_sha256": pixel_hashes,
        "pixel_hash_definition": PIXEL_HASH_DEFINITION,
        "dimensions": dimensions, "bytes": byte_sizes,
        "image_dir": str(image_dir.absolute()), "reference_dir": str(reference_dir.absolute()),
        "reference_sha256": reference_hashes,
        "reference_kind": manifest.get("reference_kind", "provided_reference"),
        "reference_policy": "Evaluation only; never used for initialization or generated-view selection",
        "counts": {"all": len(all_names), "full": len(full), "sparse": len(sparse), "test": len(test),
                   "unique_rgb": len(set(pixel_hashes.values())), "train_test_rgb_overlap": 0},
    }


def _intrinsics(value):
    matrix = np.asarray(value, dtype=np.float64)
    _require(matrix.shape == (3, 3) and np.all(np.isfinite(matrix)), "K must be finite 3x3")
    _require(np.allclose(matrix[2], [0, 0, 1], atol=1e-9)
             and abs(matrix[1, 0]) < 1e-9 and matrix[0, 0] > 0 and matrix[1, 1] > 0,
             "K must be a valid positive-focal pinhole matrix")
    return matrix


def _pose(value):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape == (3, 4):
        matrix = np.vstack((matrix, [0, 0, 0, 1]))
    _require(matrix.shape == (4, 4) and np.all(np.isfinite(matrix)), "w2c must be finite 4x4 or 3x4")
    rotation = matrix[:3, :3]
    _require(np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
             and np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5)
             and abs(np.linalg.det(rotation) - 1) < 1e-5, "w2c rotation must be proper SO(3)")
    return matrix


def interpolate_cameras(K1, K2, w2c1, w2c2, t):
    """Interpolate world camera centers linearly and c2w rotation with Slerp.

    Interpolating raw world-to-camera translations is incorrect when camera
    rotation changes. Intrinsics interpolate in their original pixel units.
    """
    from scipy.spatial.transform import Rotation, Slerp

    _require(np.isscalar(t) and np.isfinite(t) and 0 <= t <= 1, "Interpolation t must lie in [0,1]")
    K1, K2, a, b = _intrinsics(K1), _intrinsics(K2), _pose(w2c1), _pose(w2c2)
    centers = [-p[:3, :3].T @ p[:3, 3] for p in (a, b)]
    rotation = Slerp([0., 1.], Rotation.from_matrix(np.stack([a[:3, :3].T, b[:3, :3].T])))(float(t)).as_matrix().T
    center = (1 - t) * centers[0] + t * centers[1]
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, -rotation @ center
    return (1 - t) * K1 + t * K2, result


def select_intervals(names, Ks, w2cs, round_index, count):
    """Rank adjacent training-camera intervals; freeze novel target definitions.

    Round 1 uses interval midpoints. Round 2 uses quarter points, so it never
    duplicates round-1 cameras. Ranking uses only supplied predicted training
    cameras: translation/median-positive-adjacent-translation + rotation/pi.
    This function cannot inspect reference or target images/cameras.
    """
    names = _names(list(names), "predicted training camera names")
    _require(len(names) >= 2, "At least two training cameras are required")
    _require(type(round_index) is int and round_index in (1, 2), "Only rounds 1 and 2 are defined")
    _require(type(count) is int and count >= 0, "Target count must be a nonnegative integer")
    def ordered(values, label):
        if isinstance(values, Mapping):
            _require(all(n in values for n in names), f"Missing {label} for a training camera")
            return [values[n] for n in names]
        _require(len(values) == len(names), f"{label} count differs from training camera names")
        return list(values)
    intrinsics = [_intrinsics(v) for v in ordered(Ks, "K")]
    poses = [_pose(v) for v in ordered(w2cs, "w2c")]
    centers = [-p[:3, :3].T @ p[:3, 3] for p in poses]
    translations = np.array([np.linalg.norm(centers[i + 1] - centers[i]) for i in range(len(names) - 1)])
    positive = translations[translations > 1e-12]
    normalizer = float(np.median(positive)) if len(positive) else 1.
    intervals = []
    for i, translation in enumerate(translations):
        residual = poses[i + 1][:3, :3] @ poses[i][:3, :3].T
        angle = float(np.arccos(np.clip((np.trace(residual) - 1) / 2, -1, 1)))
        intervals.append((float(translation / normalizer + angle / np.pi), i))
    intervals.sort(key=lambda row: (-row[0], row[1]))
    fractions = (.5,) if round_index == 1 else (.25, .75)
    candidates = []
    for score, i in intervals:
        for t in fractions:
            K, w2c = interpolate_cameras(intrinsics[i], intrinsics[i + 1], poses[i], poses[i + 1], t)
            candidates.append({"id": f"r{round_index}_interval{i:03d}_t{int(t * 100):02d}",
                               "round": round_index, "interval_index": i,
                               "source_names": [names[i], names[i + 1]], "t": t,
                               "baseline_score": score, "K": K.tolist(), "w2c": w2c.tolist()})
    return candidates[:count]


def _rgb(value, label):
    array = np.asarray(value)
    _require(array.ndim == 3 and array.shape[2] == 3 and min(array.shape[:2]) > 0,
             f"{label} must be nonempty HxWx3 RGB")
    if array.dtype == np.uint8:
        array = array.astype(np.float32) / 255.
    else:
        array = array.astype(np.float32)
    _require(np.all(np.isfinite(array)) and np.min(array) >= 0 and np.max(array) <= 1,
             f"{label} must be finite RGB in [0,1] or uint8")
    return array


def geometry_consistency(ref_rgb, ref_depth, ref_K, ref_w2c, target_rgb, target_depth,
                         target_K, target_w2c, alpha, min_alpha=.5, relative_depth=.1,
                         max_photo=.25):
    """Conservative weights for a generated image using a real training view.

    Reproject rendered target camera-Z depth into a training reference. Keep
    pixels with sufficient rendered alpha, in-bounds positive depth, symmetric
    relative-depth agreement and generated/reference RGB MAE below max_photo.
    Reference RGB is bilinear sampled; depth is nearest sampled to avoid mixing
    foreground/background surfaces. No test/reference-ground-truth input may be
    passed here. Caller must enforce this training-only data boundary.

    Returns float32 HxW weights and JSON-serializable diagnostic counts. Weights
    are alpha*exp(-depth_error/relative_depth-photo_error/max_photo), zero outside
    the gates. Missing geometry is rejected rather than labeled trustworthy.
    """
    _require(np.isfinite(min_alpha) and 0 <= min_alpha <= 1
             and np.isfinite(relative_depth) and relative_depth > 0
             and np.isfinite(max_photo) and max_photo > 0, "Invalid consistency thresholds")
    reference, target = _rgb(ref_rgb, "Reference"), _rgb(target_rgb, "Target")
    rd, td, opacity = [np.asarray(v, dtype=np.float64) for v in (ref_depth, target_depth, alpha)]
    _require(rd.shape == reference.shape[:2] and td.shape == opacity.shape == target.shape[:2],
             "RGB/depth/alpha sizes must match within each camera")
    kr, kt, pr, pt = _intrinsics(ref_K), _intrinsics(target_K), _pose(ref_w2c), _pose(target_w2c)
    h, w = td.shape
    yy, xx = np.mgrid[:h, :w]
    rays = np.stack((xx, yy, np.ones_like(xx)), axis=-1) @ np.linalg.inv(kt).T
    valid = np.isfinite(td) & (td > 0) & np.isfinite(opacity) & (opacity >= min_alpha) & (opacity <= 1)
    target_xyz = rays * np.where(valid, td, 0)[..., None]
    world = (target_xyz - pt[:3, 3]) @ pt[:3, :3]
    in_ref = world @ pr[:3, :3].T + pr[:3, 3]
    projected = in_ref @ kr.T
    denominator = np.where(np.abs(projected[..., 2]) > 1e-12, projected[..., 2], 1.)
    u, v = projected[..., 0] / denominator, projected[..., 1] / denominator
    rh, rw = rd.shape
    inside = valid & np.all(np.isfinite(in_ref), axis=-1) & (in_ref[..., 2] > 0) & (u >= 0) & (u <= rw - 1) & (v >= 0) & (v <= rh - 1)
    safe_u, safe_v = np.clip(np.nan_to_num(u), 0, rw - 1), np.clip(np.nan_to_num(v), 0, rh - 1)
    x0, y0 = np.floor(safe_u).astype(np.int64), np.floor(safe_v).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, rw - 1), np.minimum(y0 + 1, rh - 1)
    dx, dy = (safe_u - x0)[..., None], (safe_v - y0)[..., None]
    warped = ((1 - dx) * (1 - dy) * reference[y0, x0] + dx * (1 - dy) * reference[y0, x1]
              + (1 - dx) * dy * reference[y1, x0] + dx * dy * reference[y1, x1])
    xn, yn = np.floor(safe_u + .5).astype(np.int64), np.floor(safe_v + .5).astype(np.int64)
    observed = rd[yn, xn]
    depth_error = np.abs(in_ref[..., 2] - observed) / np.maximum(np.maximum(in_ref[..., 2], observed), 1e-12)
    depth_ok = inside & np.isfinite(observed) & (observed > 0) & np.isfinite(depth_error) & (depth_error <= relative_depth)
    photo_error = np.abs(warped - target).mean(axis=-1)
    accepted = depth_ok & (photo_error <= max_photo)
    weights = np.zeros((h, w), dtype=np.float32)
    weights[accepted] = (opacity[accepted] * np.exp(-depth_error[accepted] / relative_depth
                                                 - photo_error[accepted] / max_photo)).astype(np.float32)
    summary = {"pixels": h * w, "valid_target_geometry": int(valid.sum()), "inside_reference": int(inside.sum()),
               "depth_consistent": int(depth_ok.sum()), "accepted": int(accepted.sum()),
               "accepted_fraction": float(accepted.mean()), "mean_weight": float(weights.mean()),
               "min_alpha": float(min_alpha), "relative_depth": float(relative_depth), "max_photo": float(max_photo),
               "depth_convention": "OpenCV camera Z, same reconstructed scene scale",
               "depth_sampling": "nearest", "rgb_sampling": "bilinear", "training_only": True}
    return weights, summary
