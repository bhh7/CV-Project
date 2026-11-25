"""COLMAP model I/O and similarity-aligned pose evaluation (NumPy only).

Models are dictionaries with ``cameras``, ``images`` and ``points3D`` dictionaries
indexed by COLMAP IDs. Image quaternions use Hamilton order (w, x, y, z), and
``x_camera = R @ x_world + t``. Camera coordinates are right/down/forward.
Format reference: https://colmap.github.io/format.html

The binary reader supports the standard COLMAP camera IDs 0--11. Unknown IDs
raise an error rather than guessing the variable-length parameter layout.
Distorted cameras can be read, but must be undistorted before vanilla 3DGS;
``validate_pinhole`` checks this separately from file parsing.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import struct

import numpy as np


CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
    11: ("RAD_TAN_THIN_PRISM_FISHEYE", 16),
}
_PARAM_COUNTS = dict(CAMERA_MODELS.values())


def quaternion_to_matrix(qvec):
    """Convert a nonzero Hamilton quaternion (w,x,y,z) to a proper rotation."""
    q = np.asarray(qvec, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError("Quaternion must contain four finite values in wxyz order")
    norm = np.linalg.norm(q)
    if norm < np.finfo(float).eps:
        raise ValueError("Zero quaternion does not define a rotation")
    w, x, y, z = q / norm
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def matrix_to_quaternion(matrix):
    """Convert a proper 3x3 rotation to normalized Hamilton wxyz order."""
    r = np.asarray(matrix, dtype=np.float64)
    if (r.shape != (3, 3) or not np.all(np.isfinite(r))
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(r), 1.0, atol=1e-6)):
        raise ValueError("Expected a finite proper orthonormal 3x3 rotation")
    # The symmetric eigensystem is stable near 180-degree rotations too.
    k = np.array([
        [r[0, 0] - r[1, 1] - r[2, 2], r[0, 1] + r[1, 0], r[0, 2] + r[2, 0], r[2, 1] - r[1, 2]],
        [r[0, 1] + r[1, 0], r[1, 1] - r[0, 0] - r[2, 2], r[1, 2] + r[2, 1], r[0, 2] - r[2, 0]],
        [r[0, 2] + r[2, 0], r[1, 2] + r[2, 1], r[2, 2] - r[0, 0] - r[1, 1], r[1, 0] - r[0, 1]],
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], np.trace(r)],
    ]) / 3.0
    _, vectors = np.linalg.eigh(k)
    q = vectors[:, -1][[3, 0, 1, 2]]
    return q if q[0] >= 0 else -q


def _unpack(handle, fmt):
    count = struct.calcsize(fmt)
    data = handle.read(count)
    if len(data) != count:
        raise ValueError(f"Truncated COLMAP binary file: {handle.name}")
    return struct.unpack(fmt, data)


def _read_binary(path):
    model = {"cameras": {}, "images": {}, "points3D": {}}
    with (path / "cameras.bin").open("rb") as handle:
        for _ in range(_unpack(handle, "<Q")[0]):
            camera_id, model_id, width, height = _unpack(handle, "<iiQQ")
            if model_id not in CAMERA_MODELS:
                raise ValueError(f"Unsupported COLMAP camera model ID {model_id}; convert to PINHOLE first")
            name, size = CAMERA_MODELS[model_id]
            params = np.array(_unpack(handle, "<" + "d" * size))
            model["cameras"][camera_id] = dict(
                id=camera_id, model=name, width=width, height=height, params=params)
    with (path / "images.bin").open("rb") as handle:
        for _ in range(_unpack(handle, "<Q")[0]):
            row = _unpack(handle, "<idddddddi")
            name_bytes = bytearray()
            while True:
                char = handle.read(1)
                if not char:
                    raise ValueError(f"Unterminated image name in {handle.name}")
                if char == b"\0":
                    break
                name_bytes.extend(char)
            count = _unpack(handle, "<Q")[0]
            raw = handle.read(count * 24)
            if len(raw) != count * 24:
                raise ValueError(f"Truncated image observations in {handle.name}")
            obs = np.frombuffer(raw, dtype=[("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
            image_id = row[0]
            model["images"][image_id] = dict(
                id=image_id, qvec=np.array(row[1:5]), tvec=np.array(row[5:8]),
                camera_id=row[8], name=name_bytes.decode("utf-8"),
                xys=np.column_stack((obs["x"], obs["y"])), point3D_ids=obs["id"].copy())
    with (path / "points3D.bin").open("rb") as handle:
        for _ in range(_unpack(handle, "<Q")[0]):
            row = _unpack(handle, "<QdddBBBd")
            count = _unpack(handle, "<Q")[0]
            raw = handle.read(count * 8)
            if len(raw) != count * 8:
                raise ValueError(f"Truncated point track in {handle.name}")
            track = np.frombuffer(raw, dtype="<i4").reshape(-1, 2)
            point_id = row[0]
            model["points3D"][point_id] = dict(
                id=point_id, xyz=np.array(row[1:4]), rgb=np.array(row[4:7], dtype=np.uint8),
                error=row[7], image_ids=track[:, 0].copy(), point2D_idxs=track[:, 1].copy())
    return model


def _data_lines(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith("#"):
                yield line


def _read_text(path):
    model = {"cameras": {}, "images": {}, "points3D": {}}
    for line in _data_lines(path / "cameras.txt"):
        row = line.split()
        camera_id = int(row[0])
        model["cameras"][camera_id] = dict(
            id=camera_id, model=row[1], width=int(row[2]), height=int(row[3]),
            params=np.array(row[4:], dtype=np.float64))
    # Blank second lines are meaningful for images with no feature tracks.
    with (path / "images.txt").open(encoding="utf-8") as handle:
        while True:
            line = handle.readline()
            if not line:
                break
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            row = line.strip().split(maxsplit=9)
            if len(row) != 10:
                raise ValueError(f"Invalid image pose line in {path / 'images.txt'}: {line!r}")
            observation_line = handle.readline()
            if not observation_line:
                raise ValueError("Missing second (observation) line in images.txt")
            obs = observation_line.split()
            if len(obs) % 3:
                raise ValueError("Image observations must contain X Y POINT3D_ID triplets")
            image_id = int(row[0])
            model["images"][image_id] = dict(
                id=image_id, qvec=np.array(row[1:5], dtype=float),
                tvec=np.array(row[5:8], dtype=float), camera_id=int(row[8]), name=row[9],
                xys=np.array([(float(obs[i]), float(obs[i+1])) for i in range(0, len(obs), 3)]).reshape(-1, 2),
                point3D_ids=np.array([int(obs[i+2]) for i in range(0, len(obs), 3)], dtype=np.int64))
    for line in _data_lines(path / "points3D.txt"):
        row = line.split()
        if len(row) < 8 or (len(row) - 8) % 2:
            raise ValueError("Invalid points3D.txt point or track")
        point_id = int(row[0])
        model["points3D"][point_id] = dict(
            id=point_id, xyz=np.array(row[1:4], dtype=float), rgb=np.array(row[4:7], dtype=np.uint8),
            error=float(row[7]), image_ids=np.array(row[8::2], dtype=np.int64),
            point2D_idxs=np.array(row[9::2], dtype=np.int64))
    return model


def _validate_model(model):
    names = set()
    for camera in model["cameras"].values():
        expected = _PARAM_COUNTS.get(camera["model"])
        params = np.asarray(camera["params"], dtype=float)
        if expected is None or len(params) != expected:
            raise ValueError(f"Unsupported camera model or parameter count: {camera['model']}")
        if camera["width"] <= 0 or camera["height"] <= 0 or not np.all(np.isfinite(params)):
            raise ValueError("Camera dimensions must be positive and intrinsics finite")
    for image in model["images"].values():
        if image["camera_id"] not in model["cameras"]:
            raise ValueError(f"Missing camera {image['camera_id']} for {image['name']}")
        if image["name"] in names:
            raise ValueError(f"Duplicate image name: {image['name']}")
        names.add(image["name"])
        quaternion_to_matrix(image["qvec"])
        if np.asarray(image["tvec"]).shape != (3,) or not np.all(np.isfinite(image["tvec"])):
            raise ValueError(f"Invalid translation for {image['name']}")
    for point in model["points3D"].values():
        if np.asarray(point["xyz"]).shape != (3,) or not np.all(np.isfinite(point["xyz"])):
            raise ValueError("3D point coordinates must contain three finite values")


def read_model(path):
    """Read a COLMAP sparse-model directory, preferring complete binary models.

    ``path`` must directly contain the three files (usually ``sparse/0``).
    IDs and feature tracks are retained, including untriangulated -1 IDs.
    """
    path = Path(path)
    if all((path / f"{name}.bin").is_file() for name in ("cameras", "images", "points3D")):
        model = _read_binary(path)
    elif all((path / f"{name}.txt").is_file() for name in ("cameras", "images", "points3D")):
        model = _read_text(path)
    else:
        raise FileNotFoundError(f"No complete COLMAP cameras/images/points3D model in {path}")
    _validate_model(model)
    return model


def validate_pinhole(model):
    """Reject distorted camera models, which vanilla 3DGS cannot consume."""
    _validate_model(model)
    invalid = sorted({camera["model"] for camera in model["cameras"].values()}
                     - {"PINHOLE", "SIMPLE_PINHOLE"})
    if invalid:
        raise ValueError(f"Vanilla 3DGS requires undistorted PINHOLE/SIMPLE_PINHOLE cameras; found {invalid}. Run COLMAP image_undistorter first.")


def _floats(values):
    return " ".join(format(float(value), ".17g") for value in values)


def write_model_text(model, path):
    """Write the three COLMAP text files, preserving optional feature tracks.

    Refuse a destination containing .bin models, since readers prefer those and
    would silently ignore newly written text. Use a fresh model directory.
    """
    _validate_model(model)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any((path / f"{name}.bin").exists() for name in ("cameras", "images", "points3D")):
        raise FileExistsError(f"Refusing stale binary/text COLMAP mixture in {path}; use a fresh directory")
    with (path / "cameras.txt").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n")
        for camera_id, camera in sorted(model["cameras"].items()):
            handle.write(f"{camera_id} {camera['model']} {camera['width']} {camera['height']} {_floats(camera['params'])}\n")
    with (path / "images.txt").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as (X Y POINT3D_ID)\n")
        for image_id, image in sorted(model["images"].items()):
            if any(char in image["name"] for char in "\r\n"):
                raise ValueError("Image names cannot contain newlines")
            handle.write(f"{image_id} {_floats(image['qvec'])} {_floats(image['tvec'])} {image['camera_id']} {image['name']}\n")
            xys = np.asarray(image.get("xys", [])).reshape(-1, 2)
            ids = image.get("point3D_ids", [])
            if len(xys) != len(ids):
                raise ValueError(f"Mismatched image observations for {image['name']}")
            handle.write(" ".join(f"{_floats(xy)} {int(pid)}" for xy, pid in zip(xys, ids)) + "\n")
    with (path / "points3D.txt").open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# POINT3D_ID X Y Z R G B ERROR TRACK[] as (IMAGE_ID POINT2D_IDX)\n")
        for point_id, point in sorted(model["points3D"].items()):
            image_ids = point.get("image_ids", [])
            point_idxs = point.get("point2D_idxs", [])
            if len(image_ids) != len(point_idxs):
                raise ValueError(f"Mismatched track for point {point_id}")
            track = " ".join(f"{int(i)} {int(j)}" for i, j in zip(image_ids, point_idxs))
            rgb = " ".join(str(int(c)) for c in point["rgb"])
            handle.write(f"{point_id} {_floats(point['xyz'])} {rgb} {float(point.get('error', 0)):.17g}{' ' + track if track else ''}\n")


def camera_centers(model):
    """Return {image_name: world-space camera center}, rejecting duplicate names."""
    result = {}
    for image in model["images"].values():
        if image["name"] in result:
            raise ValueError(f"Duplicate image name: {image['name']}")
        result[image["name"]] = -quaternion_to_matrix(image["qvec"]).T @ np.asarray(image["tvec"])
    return result


def fit_sim3(source, target):
    """Umeyama least-squares fit: ``target ~= scale * R @ source + t``.

    At least three noncollinear matched positions are required. Planar camera
    trajectories are valid; collinear/pure-rotation trajectories cannot fix the
    global rotation and deliberately raise an error. Reflections are forbidden.
    """
    source, target = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if (source.ndim != 2 or source.shape[1:] != (3,) or source.shape != target.shape
            or len(source) < 3 or not np.all(np.isfinite(source)) or not np.all(np.isfinite(target))):
        raise ValueError("Sim(3) alignment requires >=3 finite matched Nx3 positions")
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    source_zero, target_zero = source - source_mean, target - target_mean
    if np.linalg.matrix_rank(source_zero) < 2 or np.linalg.matrix_rank(target_zero) < 2:
        raise ValueError("Degenerate camera trajectory: Sim(3) needs noncollinear positions")
    covariance = target_zero.T @ source_zero / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    sign = np.ones(3)
    sign[-1] = -1 if np.linalg.det(u @ vt) < 0 else 1
    rotation = (u * sign) @ vt
    scale = float(np.dot(singular, sign) / np.mean(np.sum(source_zero**2, axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Sim(3) alignment produced nonpositive or invalid scale")
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def transform_model(model, scale, rotation, translation):
    """Return a deep copy in a new world frame ``x_new = s*R*x_old + t``.

    Camera rotation becomes R_camera_old @ R.T. Translation is recomputed from
    the transformed camera center; multiplying raw w2c translations by s alone
    is incorrect when the world frame rotates or moves. Intrinsics are unchanged.
    """
    rotation, translation = np.asarray(rotation, dtype=float), np.asarray(translation, dtype=float)
    matrix_to_quaternion(rotation)  # Validate rotation, including reflection.
    if not np.isfinite(scale) or scale <= 0 or translation.shape != (3,) or not np.all(np.isfinite(translation)):
        raise ValueError("Similarity needs positive finite scale and finite translation")
    transformed = deepcopy(model)
    for image in transformed["images"].values():
        old_rotation = quaternion_to_matrix(image["qvec"])
        center = -old_rotation.T @ np.asarray(image["tvec"])
        new_center = scale * rotation @ center + translation
        new_rotation = old_rotation @ rotation.T
        image["qvec"] = matrix_to_quaternion(new_rotation)
        image["tvec"] = -new_rotation @ new_center
    for point in transformed["points3D"].values():
        point["xyz"] = scale * rotation @ np.asarray(point["xyz"]) + translation
    return transformed


def pose_metrics(estimated, reference, names=None):
    """Evaluate matched camera poses after a single global Sim(3) alignment.

    Explicit ``names`` require every requested image in both models. Otherwise
    use their intersection and report counts so missing registrations are visible.
    A reference COLMAP reconstruction is a proxy, not ground truth: callers must
    retain that distinction when interpreting/labeling these numerical errors.
    """
    est_centers, ref_centers = camera_centers(estimated), camera_centers(reference)
    if names is None:
        names = sorted(est_centers.keys() & ref_centers.keys())
    else:
        names = list(names)
        if len(names) != len(set(names)):
            raise ValueError("Pose evaluation names must be unique")
        missing = set(names) - (est_centers.keys() & ref_centers.keys())
        if missing:
            raise ValueError(f"Missing requested pose evaluation images: {sorted(missing)}")
    scale, rotation, translation = fit_sim3(
        np.array([est_centers[name] for name in names]),
        np.array([ref_centers[name] for name in names]))
    aligned = transform_model(estimated, scale, rotation, translation)
    aligned_centers = camera_centers(aligned)
    estimated_by_name = {image["name"]: image for image in aligned["images"].values()}
    reference_by_name = {image["name"]: image for image in reference["images"].values()}
    distances, angles = [], []
    for name in names:
        distances.append(float(np.linalg.norm(aligned_centers[name] - ref_centers[name])))
        residual = (quaternion_to_matrix(estimated_by_name[name]["qvec"])
                    @ quaternion_to_matrix(reference_by_name[name]["qvec"]).T)
        angles.append(float(np.degrees(np.arccos(np.clip((np.trace(residual) - 1) / 2, -1, 1)))))
    return {
        "matched_count": len(names), "estimated_count": len(est_centers), "reference_count": len(ref_centers),
        "ate_rmse": float(np.sqrt(np.mean(np.square(distances)))),
        "rotation_mean_deg": float(np.mean(angles)), "rotation_median_deg": float(np.median(angles)),
        "scale": scale, "alignment_rotation": rotation.tolist(), "alignment_translation": translation.tolist(),
        "per_image": [{"name": name, "translation_error": d, "rotation_error_deg": a}
                      for name, d, a in zip(names, distances, angles)],
    }
