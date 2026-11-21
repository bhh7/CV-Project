"""Import a frozen i3dgs hierarchy as an explicit global-world leaf model.

The audited i3dgs ``HierarchyIOMixin`` stores raw Gaussian parameters in world
coordinates and flattens SH as (coefficient, RGB).  Standard 3DGS PLY instead
flattens its non-DC SH as (RGB, coefficient).  This adapter changes that storage
layout only, selecting rows whose four children are negative.  It never
estimates cameras, rotates SH, activates raw parameters, or resumes training.
The exported finest leaf representation differs from i3dgs's view-adaptive cut;
all Part 3 branches must use this same exported baseline representation.
"""
from __future__ import annotations

from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import re
import uuid

import numpy as np


SH_LAYOUT_PREFIX = "on-the-fly-sh-layout "


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _signature(path):
    state = Path(path).stat()
    return tuple(getattr(state, name) for name in
                 ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"))


def _numbered_fields(dtype, prefix, expected=None):
    fields = [name for name in dtype.names if name.startswith(prefix)]
    _require(all(re.fullmatch(re.escape(prefix) + r"[0-9]+", name) for name in fields),
             f"Malformed {prefix} field name")
    fields.sort(key=lambda name: int(name[len(prefix):]))
    _require(fields == [f"{prefix}{i}" for i in range(len(fields))],
             f"Noncontiguous {prefix} fields")
    if expected is not None:
        _require(len(fields) == expected, f"Expected {expected} {prefix} fields")
    return fields


def _integer_column(vertices, name):
    column = vertices[name]
    _require(column.ndim == 1 and column.dtype.kind in "iu", f"{name} must be scalar integer")
    # Input files are expected int32, but accept a larger nonoverflowing integer
    # PLY field rather than narrowing its value before validating the topology.
    if column.dtype.kind == "u":
        _require(not len(column) or column.max() <= np.iinfo(np.int64).max,
                 f"{name} exceeds int64")
    return column.astype(np.int64, copy=False)


def _validate_topology(vertices):
    count = len(vertices)
    fields = _numbered_fields(vertices.dtype, "child_", 4)
    _require("parent" in vertices.dtype.names and "id_in_hierarchy" in vertices.dtype.names,
             "Expected a complete i3dgs hierarchy, not an ambiguous external leaf PLY")
    children = np.stack([_integer_column(vertices, f) for f in fields], axis=1)
    parent = _integer_column(vertices, "parent")
    identities = _integer_column(vertices, "id_in_hierarchy")
    _require(np.array_equal(identities, np.arange(count, dtype=np.int64)),
             "Hierarchy IDs must match saved CPU row indices")
    _require(np.all(children < count) and np.all(parent < count),
             "Hierarchy child or parent index is out of bounds")
    rows, slots = np.nonzero(children >= 0)
    child_ids = children[rows, slots]
    _require(np.all(child_ids != rows), "A hierarchy node cannot be its own child")
    # i3dgs has a tree/forest hierarchy: a child must have exactly one parent.
    incoming = np.bincount(child_ids, minlength=count)
    _require(np.all(incoming <= 1), "Repeated child or multiple-parent hierarchy")
    expected_parent = np.full(count, -1, dtype=np.int64)
    expected_parent[child_ids] = rows
    _require(np.all(np.where(parent >= 0, parent, -1) == expected_parent),
             "Hierarchy parent fields disagree with its child edges")
    remaining = incoming.copy()
    queue = deque(np.flatnonzero(remaining == 0).tolist())
    visited = 0
    while queue:
        row = queue.popleft()
        visited += 1
        for child in children[row]:
            if child >= 0:
                remaining[child] -= 1
                if remaining[child] == 0:
                    queue.append(int(child))
    _require(visited == count, "Cyclic hierarchy cannot be exported")
    leaves = np.flatnonzero((children < 0).all(axis=1))
    _require(len(leaves) > 0, "Hierarchy has no leaves")
    if "kf_id" in vertices.dtype.names:
        _integer_column(vertices, "kf_id")
    return leaves, {
        "nodes": count, "leaves": int(len(leaves)), "internal_nodes": int(count - len(leaves)),
        "roots": int((incoming == 0).sum()), "edges": int(len(child_ids)),
        "validated_acyclic_forest": True,
        "validated_parent_child_agreement": True,
        "validated_hierarchy_ids_equal_row_indices": True,
    }


def _publish_new(temporary, destination):
    # A same-filesystem hard link atomically refuses an existing destination;
    # replace()/rename() could otherwise overwrite a concurrent collaborator.
    os.link(temporary, destination)
    Path(temporary).unlink()


def export_i3dgs_leaves(source_ply, dest_ply, metadata_path):
    """Export raw finest-leaf Gaussians; refuse every existing output path.

    Metadata includes whole-file SHA256 for the immutable source and output,
    topology counts, the source row-index digest, and exact layout/parameter
    semantics.  Re-reading verifies all written Gaussian values bit for bit.
    ``metadata_path`` is the NEW conversion provenance file, not the source
    i3dgs scene's ``metadata.json``.
    """
    from plyfile import PlyData, PlyElement

    source = Path(source_ply).expanduser().resolve(strict=True)
    dest = Path(dest_ply).expanduser().absolute()
    metadata = Path(metadata_path).expanduser().absolute()
    _require(source.is_file(), "Source hierarchy must be a file")
    _require(dest.resolve() != source and metadata.resolve() != source
             and dest.resolve() != metadata.resolve(), "Source and output paths must be distinct")
    if dest.exists() or dest.is_symlink() or metadata.exists() or metadata.is_symlink():
        raise FileExistsError("Refusing to overwrite an exported model or conversion metadata")
    original_signature, source_hash = _signature(source), _sha256(source)
    ply = PlyData.read(str(source), mmap=False)
    _require([element.name for element in ply.elements] == ["vertex"],
             "Hierarchy PLY must contain only the Gaussian vertex element")
    vertices = ply["vertex"].data
    _require(len(vertices) > 0, "Hierarchy PLY is empty")
    required = ["x", "y", "z", "opacity"]
    required += _numbered_fields(vertices.dtype, "f_dc_", 3)
    rest_fields = _numbered_fields(vertices.dtype, "f_rest_")
    _require(len(rest_fields) % 3 == 0, "Non-DC SH fields must come in RGB triplets")
    coefficients = len(rest_fields) // 3
    degree = math.isqrt(coefficients + 1) - 1
    _require((degree + 1) ** 2 - 1 == coefficients and 0 <= degree <= 3,
             "Unsupported or incomplete standard 3DGS SH degree")
    required += rest_fields
    required += _numbered_fields(vertices.dtype, "scale_", 3)
    required += _numbered_fields(vertices.dtype, "rot_", 4)
    for field in required:
        _require(field in vertices.dtype.names, f"Missing Gaussian parameter {field}")
        values = vertices[field]
        _require(values.ndim == 1 and values.dtype.kind == "f" and values.dtype.itemsize == 4,
                 f"Expected raw float32 Gaussian parameter {field}")
        _require(np.isfinite(values).all(), f"Nonfinite Gaussian parameter {field}")
    rotations = np.stack([vertices[f"rot_{i}"] for i in range(4)], axis=1)
    _require(np.all(np.linalg.norm(rotations.astype(np.float64), axis=1) > 1e-12),
             "A zero quaternion cannot represent a Gaussian rotation")
    declared = [c[len(SH_LAYOUT_PREFIX):].strip() for c in ply.comments
                if c.startswith(SH_LAYOUT_PREFIX)]
    _require(not declared or set(declared) == {"coeff-major"},
             "Hierarchy SH layout contradicts the audited coefficient-major save format")
    leaves, topology = _validate_topology(vertices)
    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += [f"f_dc_{i}" for i in range(3)] + rest_fields + ["opacity"]
    names += [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    exported = np.zeros(len(leaves), dtype=[(name, "<f4") for name in names])
    for field in required:
        if not field.startswith("f_rest_"):
            exported[field] = vertices[field][leaves]
    if coefficients:
        source_sh = np.stack([vertices[f][leaves] for f in rest_fields], axis=1)
        channel_major = source_sh.reshape(len(leaves), coefficients, 3).transpose(0, 2, 1).reshape(len(leaves), -1)
        for i, field in enumerate(rest_fields):
            exported[field] = channel_major[:, i]
    dest.parent.mkdir(parents=True, exist_ok=True)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_name(dest.name + f".{uuid.uuid4().hex}.partial")
    # The source file is never opened for writing, including on validation
    # failure. A failed conversion never replaces a previously valid output.
    with temporary.open("xb") as stream:
        PlyData([PlyElement.describe(exported, "vertex")], text=False, byte_order="<",
                comments=[SH_LAYOUT_PREFIX + "channel-major",
                          "i3dgs finest leaves; unchanged world Gaussian parameters"]).write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    reread = PlyData.read(str(temporary), mmap=False)["vertex"].data
    _require(reread.dtype.names == exported.dtype.names and len(reread) == len(exported),
             "Exported PLY structure changed during writing")
    for field in names:
        _require(np.asarray(reread[field], dtype="<f4").tobytes()
                 == np.asarray(exported[field], dtype="<f4").tobytes(),
                 f"Exported PLY failed exact parameter roundtrip: {field}")
    _require(_signature(source) == original_signature and _sha256(source) == source_hash,
             "Original hierarchy changed during conversion")
    output_hash = _sha256(temporary)
    record = {
        "schema": 1, "operation": "i3dgs_global_world_finest_leaf_export",
        "source": str(source), "source_bytes": source.stat().st_size, "source_sha256": source_hash,
        "destination": str(dest), "destination_bytes": temporary.stat().st_size,
        "destination_sha256": output_hash, **topology,
        "leaf_criterion": "all(child_0,child_1,child_2,child_3 < 0)",
        "output_row_order": "increasing source vertex row index",
        "source_leaf_row_indices_sha256": hashlib.sha256(leaves.astype("<i8").tobytes()).hexdigest(),
        "source_sh_layout": "coefficient-major (N, nonDC_coefficients, RGB)",
        "destination_sh_layout": "channel-major (N, RGB, nonDC_coefficients)",
        "sh_degree": degree, "floating_dtype": "float32",
        "raw_parameters_preserved": ["xyz_world", "SH", "opacity_logits", "log_scales", "raw_quaternion_wxyz"],
        "representation_change": "View-independent finest leaf cut; not the original adaptive hierarchy cut",
        "world_transform": "identity; no camera transform or SH rotation",
        "parameter_roundtrip_bit_exact": True, "source_unchanged": True,
        "optimizer_semantics": "No historic optimizer state imported; subsequent refinement starts fresh Adam",
    }
    _publish_new(temporary, dest)
    # Exclusive metadata creation also refuses a concurrent existing file.
    with metadata.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return record


def parse_i3dgs_training_cameras(metadata_path):
    """Read saved training keyframes and prove their K/poses match saved BIN.

    Camera centers are ``((width-1)/2, (height-1)/2)`` and per-keyframe focal
    length is used on both axes, as in the audited ``Keyframe.get_K``.  The
    metadata's ``Rt`` is estimated OpenCV w2c; ``info.gt_Rt`` is never used.
    This returns ONLY saved, non-test keyframes. Observed sparse input frames
    without a saved keyframe/pose cannot be added using reference/GT cameras.
    """
    from part1.geometry import read_model, quaternion_to_matrix

    path = Path(metadata_path).expanduser().resolve(strict=True)
    signature, metadata_hash = _signature(path), _sha256(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(payload, dict) and isinstance(payload.get("config"), dict),
             "Malformed i3dgs scene metadata")
    config = payload["config"]
    width, height = config.get("width"), config.get("height")
    _require(type(width) is int and type(height) is int and width > 0 and height > 0,
             "Invalid saved camera dimensions")
    keyframes = payload.get("keyframes")
    _require(isinstance(keyframes, list) and keyframes, "No saved keyframes")
    if "num keyframes" in payload:
        _require(payload["num keyframes"] == len(keyframes), "Saved keyframe count differs")
    sparse = path.parent / "sparse" / "0"
    binary = [sparse / f"{stem}.bin" for stem in ("cameras", "images", "points3D")]
    _require(all(p.is_file() for p in binary), "Missing saved i3dgs COLMAP BIN camera triplet")
    bin_signatures = {p.name: _signature(p) for p in binary}
    bin_hashes = {p.name: _sha256(p) for p in binary}
    colmap = read_model(sparse)
    by_name = {image["name"]: image for image in colmap["images"].values()}
    names, result = [], []
    for index, keyframe in enumerate(keyframes):
        _require(isinstance(keyframe, dict) and isinstance(keyframe.get("info"), dict),
                 "Malformed saved keyframe")
        info = keyframe["info"]
        name, is_test = info.get("name"), info.get("is_test")
        _require(isinstance(name, str) and name and Path(name).name == name
                 and not any(c in name for c in ("/", "\\", "\x00", "\r", "\n")),
                 "Saved keyframe needs an explicit safe source-image name")
        _require(type(is_test) is bool, "Each keyframe must explicitly declare is_test")
        _require(name not in names and name in by_name, "Missing or repeated saved keyframe camera")
        names.append(name)
        focal = keyframe.get("f")
        _require(isinstance(focal, (int, float)) and not isinstance(focal, bool)
                 and np.isfinite(focal) and focal > 0, "Invalid saved keyframe focal length")
        K = np.array([[focal, 0, (width - 1) / 2],
                      [0, focal, (height - 1) / 2], [0, 0, 1]], dtype=np.float64)
        pose = np.asarray(keyframe.get("Rt"), dtype=np.float64)
        _require(pose.shape == (4, 4) and np.isfinite(pose).all()
                 and np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8)
                 and np.allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-5)
                 and np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-5),
                 "Invalid saved estimated world-to-camera pose")
        image = by_name[name]
        intrinsics = colmap["cameras"][image["camera_id"]]
        _require(intrinsics["width"] == width and intrinsics["height"] == height,
                 "BIN and metadata camera dimensions differ")
        if intrinsics["model"] == "SIMPLE_PINHOLE":
            fx, cx, cy = intrinsics["params"]
            fy = fx
        elif intrinsics["model"] == "PINHOLE":
            fx, fy, cx, cy = intrinsics["params"]
        else:
            raise ValueError("Saved i3dgs camera must be undistorted pinhole")
        bin_K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        bin_pose = np.eye(4)
        bin_pose[:3, :3] = quaternion_to_matrix(image["qvec"])
        bin_pose[:3, 3] = image["tvec"]
        K_error = float(np.abs(K - bin_K).max())
        pose_error = float(np.abs(pose - bin_pose).max())
        _require(K_error <= 1e-6 and pose_error <= 2e-6,
                 f"Saved BIN camera disagrees with metadata for {name}")
        if not is_test:
            result.append({"name": name, "keyframe_index": index, "w2c": pose.tolist(),
                           "K": K.tolist(), "width": width, "height": height,
                           "is_test": False, "metadata_sha256": metadata_hash,
                           "saved_camera_bin_sha256": bin_hashes,
                           "bin_intrinsics_max_abs_error": K_error,
                           "bin_pose_max_abs_error": pose_error,
                           "camera_source": "saved i3dgs estimated keyframe; no GT/reference pose"})
    _require(set(names) == set(by_name), "Saved BIN camera names differ from metadata keyframes")
    _require(result, "No saved training keyframes remain")
    _require(_signature(path) == signature and _sha256(path) == metadata_hash,
             "Metadata changed while importing cameras")
    _require(all(_signature(p) == bin_signatures[p.name] and _sha256(p) == bin_hashes[p.name]
                 for p in binary), "Saved BIN cameras changed while importing")
    return result
