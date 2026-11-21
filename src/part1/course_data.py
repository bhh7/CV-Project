"""Convert the course ZIP or read-only extracted data into COLMAP inputs.

Example::

    python -m part1.course_data --archive data/Project4.zip \
        --output data/course_prepared --json-pose-convention c2w_xyzw

For the shared GPU server, use ``--input-root`` and ``--image-mode symlink``
to reference unmodified JSON-scene RGBs directly. Waymo undistortion always
creates new files outside the source tree.

The DL3DV and Waymo conventions are verified against the official S3PO-GS
loader. The Re10k JSON has the same schema, but its convention has not been
independently documented in that loader; selecting a JSON convention explicitly
is required and this uncertainty is retained in import_metadata.json.

Reference cameras are for evaluation only. Output points3D.txt is deliberately
empty: no supplied ground-truth depth or full-sequence geometry seeds training.

Primary format evidence:
https://github.com/3DAgentWorld/S3PO-GS/blob/main/utils/dataset.py
https://github.com/3DAgentWorld/S3PO-GS/blob/main/configs/mono/waymo/405841.yaml
"""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .geometry import matrix_to_quaternion, quaternion_to_matrix, write_model_text


SCENES = ("Waymo-405841", "Dl3dv-2", "Re10k-1")
JSON_CONVENTIONS = ("c2w_xyzw", "w2c_xyzw", "c2w_opengl_xyzw")
LOADER_SOURCE = "https://github.com/3DAgentWorld/S3PO-GS/blob/main/utils/dataset.py"
WAYMO_CONFIG = "https://github.com/3DAgentWorld/S3PO-GS/blob/main/configs/mono/waymo/405841.yaml"


class DirectorySource:
    """Read an extracted course tree without modifying it or following escapes.

    The small ``read`` / ``namelist`` interface matches ``ZipFile``. Source
    hashes record the actual members read, rather than pretending an extracted
    directory still has a verified ZIP digest.
    """

    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)
        self.member_sha256 = {}

    def path_for(self, member):
        if not isinstance(member, str) or not member or "\\" in member:
            raise ValueError(f"Unsafe source member: {member!r}")
        relative = PurePosixPath(member)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe source member: {member!r}")
        resolved = (self.root / Path(*relative.parts)).resolve(strict=True)
        if not resolved.is_relative_to(self.root):
            raise ValueError(f"Source member escapes --input-root: {member!r}")
        if not resolved.is_file():
            raise ValueError(f"Source member is not a regular file: {member!r}")
        return resolved

    def namelist(self):
        names = []
        for path in sorted(self.root.rglob("*")):
            # rglob does not descend through directory symlinks. Validate any
            # link itself nevertheless so an external tree is never accepted.
            if path.is_symlink():
                resolved = path.resolve(strict=True)
                if not resolved.is_relative_to(self.root):
                    raise ValueError(f"Source symlink escapes --input-root: {path}")
            if path.is_file():
                names.append(path.relative_to(self.root).as_posix())
        return names

    def read(self, member):
        data = self.path_for(member).read_bytes()
        self.member_sha256[member] = _sha256(data)
        return data
COURSE_ARCHIVE_SHA256 = "29132c521880783c6e0fe7149503955bf8430a4ebe8a632f8b236abf9900491f"


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def normalized_intrinsics(record, width, height):
    """JSON stores fx,cx / width and fy,cy / height; map back to pixel K."""
    values = np.array([record[key] for key in ("fx", "fy", "cx", "cy")], dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values[:2] <= 0) or width <= 0 or height <= 0:
        raise ValueError("Invalid normalized intrinsics or image size")
    fx, fy, cx, cy = values * [width, height, width, height]
    return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])


def json_world_to_camera(record, convention):
    """Convert explicitly declared JSON xyzw pose convention into CV w2c."""
    if convention not in JSON_CONVENTIONS:
        raise ValueError(f"Explicit JSON pose convention required: {JSON_CONVENTIONS}")
    quat, trans = np.asarray(record["cam_quat"], dtype=float), np.asarray(record["cam_trans"], dtype=float)
    if quat.shape != (4,) or trans.shape != (3,) or not np.all(np.isfinite(trans)):
        raise ValueError("JSON camera pose needs finite xyzw quaternion and translation")
    rotation = quaternion_to_matrix(quat[[3, 0, 1, 2]])
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, trans
    if convention == "c2w_opengl_xyzw":
        # Convert local camera axes right/up/back to right/down/forward.
        pose = pose @ np.diag([1., -1., -1., 1.])
    return np.linalg.inv(pose) if convention.startswith("c2w") else pose


def parse_waymo_calibration(text):
    """Read the named intrinsic/distortion entries, retaining the extrinsic only as metadata."""
    pairs = dict(re.findall(r"\b(fx|fy|cx|cy|k1|k2|p1|p2|k3):\s*([-+0-9.eE]+)", text))
    missing = {"fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"} - pairs.keys()
    if missing:
        raise ValueError(f"Waymo calibration missing entries: {sorted(missing)}")
    values = {key: float(value) for key, value in pairs.items()}
    if not np.all(np.isfinite(list(values.values()))) or min(values["fx"], values["fy"]) <= 0:
        raise ValueError("Waymo intrinsics/distortion must be finite with positive focal lengths")
    k = np.array([[values["fx"], 0., values["cx"]],
                  [0., values["fy"], values["cy"]], [0., 0., 1.]])
    distortion = np.array([values[key] for key in ("k1", "k2", "p1", "p2", "k3")])
    return k, distortion


def _validate_w2c(pose):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (4, 4) or not np.all(np.isfinite(pose)) or not np.allclose(pose[3], [0, 0, 0, 1]):
        raise ValueError("Expected finite homogeneous 4x4 pose")
    matrix_to_quaternion(pose[:3, :3])
    return pose


def _safe_image_name(name):
    if (not isinstance(name, str) or not name or PurePosixPath(name).name != name
            or "\\" in name or name in {".", ".."}):
        raise ValueError(f"Unsafe or nested image filename: {name!r}")
    return name


def _direct_images(names, folder):
    prefix = folder.rstrip("/") + "/"
    return sorted(name for name in names if name.startswith(prefix)
                  and "/" not in name[len(prefix):]
                  and PurePosixPath(name).suffix.lower() in {".png", ".jpg", ".jpeg"})


def _add_camera(model, index, name, width, height, k, w2c):
    w2c = _validate_w2c(w2c)
    model["cameras"][index] = dict(id=index, model="PINHOLE", width=width, height=height,
                                    params=np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2]]))
    model["images"][index] = dict(id=index, name=name, camera_id=index,
                                   qvec=matrix_to_quaternion(w2c[:3, :3]), tvec=w2c[:3, 3],
                                   xys=np.empty((0, 2)), point3D_ids=np.empty(0, dtype=np.int64))


def _convert_json_scene(archive, names, scene, target, convention, image_mode="copy"):
    prefix, folder = ("DL3DV-2", "rgb") if scene == "Dl3dv-2" else ("Re10k-1", "images")
    camera_member = f"{prefix}/cameras.json"
    camera_bytes = archive.read(camera_member)
    records = json.loads(camera_bytes)
    if not isinstance(records, list) or not records:
        raise ValueError(f"No camera records in {camera_member}")
    by_name = {}
    for record in records:
        name = _safe_image_name(record["image_name"])
        if name in by_name:
            raise ValueError(f"Duplicate camera record: {name}")
        by_name[name] = record
    members = _direct_images(names, f"{prefix}/{folder}")
    available = {PurePosixPath(member).name for member in members}
    if available != set(by_name):
        raise ValueError(f"JSON image/pose names mismatch in {scene}: images_only={sorted(available-set(by_name))}, poses_only={sorted(set(by_name)-available)}")
    model = {"cameras": {}, "images": {}, "points3D": {}}
    evidence = []
    for index, member in enumerate(members, 1):
        name = PurePosixPath(member).name
        data = archive.read(member)
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            image.verify()
        record = by_name[name]
        k = normalized_intrinsics(record, width, height)
        _add_camera(model, index, name, width, height, k, json_world_to_camera(record, convention))
        if image_mode == "symlink":
            if not isinstance(archive, DirectorySource):
                raise ValueError("Symlink image mode requires --input-root")
            (target / "images" / name).symlink_to(archive.path_for(member))
        elif image_mode == "copy":
            (target / "images" / name).write_bytes(data)
        else:
            raise ValueError("image_mode must be copy or symlink")
        evidence.append(dict(name=name, source_member=member, source_sha256=_sha256(data),
                             output_sha256=_sha256(data), width=width, height=height))
    ignored = [member for member in names if member.startswith(prefix + "/") and ".ipynb_checkpoints/" in member]
    verified = scene == "Dl3dv-2" and convention == "c2w_xyzw"
    metadata = dict(scene=scene, image_count=len(members), source_camera_count=len(records),
                    pose_source=camera_member, pose_source_sha256=_sha256(camera_bytes),
                    pose_convention=convention,
                    pose_convention_status="verified_official_loader" if verified else "explicit_configuration_not_independently_verified",
                    pose_convention_evidence=LOADER_SOURCE if verified else None,
                    recommended_reference_kind="provided_reference",
                    intrinsics_scaling="fx,cx multiplied by actual image width; fy,cy by actual image height",
                    undistortion=dict(applied=False, reason="Course JSON supplies pinhole intrinsics; no distortion coefficients supplied"),
                    ignored_notebook_checkpoint_members=len(ignored), frames=evidence)
    return model, metadata


def _convert_waymo(archive, names, target, convention):
    if convention not in {"c2w", "w2c"}:
        raise ValueError("Waymo pose convention must be c2w or w2c")
    import cv2

    prefix = "405841/FRONT"
    members = _direct_images(names, f"{prefix}/rgb")
    if not members:
        raise ValueError("Waymo FRONT RGB images missing")
    model = {"cameras": {}, "images": {}, "points3D": {}}
    frames, calibration_hashes, pose_hashes = [], {}, {}
    remaps = {}
    for index, member in enumerate(members, 1):
        name = _safe_image_name(PurePosixPath(member).name)
        stem = PurePosixPath(name).stem
        pose_member, calib_member = f"{prefix}/gt/{stem}.txt", f"{prefix}/calib/{stem}.txt"
        pose_bytes, calib_bytes, image_bytes = archive.read(pose_member), archive.read(calib_member), archive.read(member)
        pose = _validate_w2c(np.loadtxt(StringIO(pose_bytes.decode("utf-8"))))
        w2c = np.linalg.inv(pose) if convention == "c2w" else pose
        k, distortion = parse_waymo_calibration(calib_bytes.decode("utf-8"))
        decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError(f"Cannot decode Waymo RGB: {member}")
        height, width = decoded.shape[:2]
        key = (width, height, *k.ravel(), *distortion)
        if key not in remaps:
            # Match the official S3PO-GS loader, including original output K.
            remaps[key] = cv2.initUndistortRectifyMap(k, distortion, np.eye(3), k, (width, height), cv2.CV_32FC1)
        undistorted = cv2.remap(decoded, *remaps[key], interpolation=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        output_name = stem + ".png"
        success, encoded = cv2.imencode(".png", undistorted, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not success:
            raise ValueError(f"Cannot encode undistorted Waymo RGB: {member}")
        output_bytes = encoded.tobytes()
        (target / "images" / output_name).write_bytes(output_bytes)
        _add_camera(model, index, output_name, width, height, k, w2c)
        calibration_hashes[calib_member], pose_hashes[pose_member] = _sha256(calib_bytes), _sha256(pose_bytes)
        frames.append(dict(name=output_name, source_member=member, source_sha256=_sha256(image_bytes),
                           output_sha256=_sha256(output_bytes), width=width, height=height,
                           pose_member=pose_member, calib_member=calib_member,
                           distortion=distortion.tolist()))
    pose_members = sorted(name for name in names if name.startswith(f"{prefix}/gt/") and name.endswith(".txt"))
    calibration_members = sorted(name for name in names if name.startswith(f"{prefix}/calib/") and name.endswith(".txt"))
    image_stems = {PurePosixPath(member).stem for member in members}
    orphan_poses = [member for member in pose_members if PurePosixPath(member).stem not in image_stems]
    metadata = dict(scene="Waymo-405841", image_count=len(members), source_camera_count=len(pose_members),
                    source_calibration_count=len(calibration_members), pose_source=f"{prefix}/gt/*.txt",
                    pose_convention=convention,
                    pose_convention_status="verified_official_loader" if convention == "c2w" else "explicit_override_not_verified",
                    pose_convention_evidence=LOADER_SOURCE, recommended_reference_kind="provided_reference",
                    calibration_evidence=WAYMO_CONFIG,
                    intrinsics_scaling="Pixel intrinsics used at the supplied RGB dimensions; no resize",
                    undistortion=dict(applied=True, library="OpenCV", opencv_version=cv2.__version__,
                                      distortion_order=["k1", "k2", "p1", "p2", "k3"],
                                      output_intrinsics="unchanged K", output_dimensions="unchanged",
                                      interpolation="INTER_LINEAR", border="constant black; retained consistently for all methods"),
                    ignored_extrinsic="Tr_velo_to_cam is not applied: gt already contains camera c2w poses",
                    ignored_depth="Supplied depth and gt_old are not read or used for initialization",
                    orphan_pose_members_without_rgb=orphan_poses,
                    calibration_sha256=calibration_hashes, pose_sha256=pose_hashes, frames=frames)
    return model, metadata


def convert_archive(archive_path, output, json_pose_convention=None, waymo_pose_convention="c2w", scenes=SCENES,
                    image_mode="copy"):
    """Convert selected scenes; refuse overwriting any existing scene directory."""
    if image_mode != "copy":
        raise ValueError("Symlink image mode requires --input-root; ZIP members have no persistent source path")
    archive_path, output = Path(archive_path), Path(output)
    scenes = tuple(scenes)
    if not scenes or len(scenes) != len(set(scenes)) or set(scenes) - set(SCENES):
        raise ValueError(f"Select unique scenes from {SCENES}")
    if any(scene != "Waymo-405841" for scene in scenes) and json_pose_convention not in JSON_CONVENTIONS:
        raise ValueError("Pass --json-pose-convention explicitly; Re10k pose semantics require verification")
    if any((output / scene).exists() for scene in scenes):
        raise FileExistsError("Converted scene already exists; use a fresh output directory")
    archive_hash = _file_sha256(archive_path)
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(schema=1, archive=str(archive_path.resolve()), archive_sha256=archive_hash, scenes=[])
    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Archive contains duplicate member paths")
        for scene in scenes:
            target = output / scene
            (target / "images").mkdir(parents=True)
            if scene == "Waymo-405841":
                model, metadata = _convert_waymo(archive, names, target, waymo_pose_convention)
            else:
                model, metadata = _convert_json_scene(archive, names, scene, target, json_pose_convention)
            if (scene == "Re10k-1" and json_pose_convention == "c2w_xyzw"
                    and archive_hash == COURSE_ARCHIVE_SHA256):
                metadata.update(pose_convention_status="empirically_validated_for_this_archive",
                                pose_convention_evidence="docs/pose_conventions.md",
                                pose_convention_validation="Four SIFT correspondence pairs support c2w+xyzw by Sampson error and positive-depth triangulation; no official course JSON parser found.")
            write_model_text(model, target / "sparse/0")
            metadata.update(schema=1, archive_sha256=archive_hash, source_archive=str(archive_path.resolve()),
                            geometry_policy="empty points3D; reference cameras only, not training initialization",
                            output_camera_model="PINHOLE", output_pose_convention="OpenCV w2c Hamilton wxyz")
            _save_json(target / "import_metadata.json", metadata)
            summary["scenes"].append(dict(scene=scene, image_count=metadata["image_count"],
                                           pose_convention_status=metadata["pose_convention_status"],
                                           recommended_reference_kind=metadata["recommended_reference_kind"]))
            print(f"Converted {scene}: {metadata['image_count']} images -> {target}", flush=True)
    _save_json(output / "import_index.json", summary)
    return summary


def convert_directory(input_root, output, json_pose_convention=None, waymo_pose_convention="c2w",
                      scenes=SCENES, image_mode="copy"):
    """Convert a read-only extracted dataset, linking unmodified JSON images.

    Waymo is always written as newly undistorted PNGs. Metadata hashes the
    actual source members and output images; ``archive_sha256`` remains null.
    The output tree must be separate from the supplied shared source tree.
    """
    source = DirectorySource(input_root)
    output = Path(output).resolve()
    if output.is_relative_to(source.root):
        raise ValueError("Output must be outside the read-only --input-root tree")
    scenes = tuple(scenes)
    if not scenes or len(scenes) != len(set(scenes)) or set(scenes) - set(SCENES):
        raise ValueError(f"Select unique scenes from {SCENES}")
    if image_mode not in {"copy", "symlink"}:
        raise ValueError("image_mode must be copy or symlink")
    if any(scene != "Waymo-405841" for scene in scenes) and json_pose_convention not in JSON_CONVENTIONS:
        raise ValueError("Pass --json-pose-convention explicitly for extracted JSON scenes")
    if any((output / scene).exists() for scene in scenes):
        raise FileExistsError("Converted scene already exists; use a fresh output directory")
    # Validate all source paths before creating any output. No extraction or
    # writes are performed in the input tree, including notebook cache files.
    names = source.namelist()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(schema=1, archive=None, archive_sha256=None,
                   input_root=str(source.root), source_kind="directory", scenes=[])
    for scene in scenes:
        target = output / scene
        (target / "images").mkdir(parents=True)
        previous_members = set(source.member_sha256)
        if scene == "Waymo-405841":
            model, metadata = _convert_waymo(source, names, target, waymo_pose_convention)
        else:
            model, metadata = _convert_json_scene(source, names, scene, target,
                                                  json_pose_convention, image_mode=image_mode)
        write_model_text(model, target / "sparse/0")
        source_hashes = {member: source.member_sha256[member]
                         for member in sorted(set(source.member_sha256) - previous_members)}
        output_hashes = {frame["name"]: frame["output_sha256"] for frame in metadata["frames"]}
        camera_hashes = {filename: _file_sha256(target / "sparse/0" / filename)
                         for filename in ["cameras.txt", "images.txt", "points3D.txt"]}
        payload = {"source_member_sha256": source_hashes, "output_image_sha256": output_hashes,
                   "output_camera_sha256": camera_hashes, "pose_convention": metadata["pose_convention"]}
        fingerprint = _sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        metadata.update(schema=1, archive_sha256=None, source_archive=None,
                        input_root=str(source.root), source_kind="directory",
                        image_mode="generated_undistorted" if scene == "Waymo-405841" else image_mode,
                        source_member_sha256=source_hashes, output_camera_sha256=camera_hashes,
                        manifest_hash=fingerprint,
                        recommended_reference_kind="provided_reference",
                        geometry_policy="empty points3D; reference cameras only, not training initialization",
                        output_camera_model="PINHOLE", output_pose_convention="OpenCV w2c Hamilton wxyz")
        if scene == "Re10k-1":
            # An extracted tree is not automatically identical to the exact
            # archive used in the recorded empirical convention validation.
            metadata.update(pose_convention_status="explicit_configuration_not_independently_verified",
                            pose_convention_evidence=None,
                            pose_convention_note="Directory input has no verified archive digest; see docs/pose_conventions.md for evidence limited to the known course ZIP")
        _save_json(target / "import_metadata.json", metadata)
        summary["scenes"].append(dict(scene=scene, image_count=metadata["image_count"],
                                       pose_convention_status=metadata["pose_convention_status"],
                                       recommended_reference_kind=metadata["recommended_reference_kind"],
                                       manifest_hash=fingerprint))
        print(f"Converted {scene}: {metadata['image_count']} images -> {target}", flush=True)
    summary["manifest_hash"] = _sha256(json.dumps(summary["scenes"], sort_keys=True,
                                                 separators=(",", ":")).encode("utf-8"))
    _save_json(output / "import_index.json", summary)
    return summary


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="Original Project4 ZIP")
    source.add_argument("--input-root", type=Path, help="Read-only extracted course project4_3d directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-mode", choices=["copy", "symlink"], default="copy",
                        help="JSON image storage; symlink requires --input-root. Waymo is always undistorted into new files.")
    parser.add_argument("--json-pose-convention", choices=JSON_CONVENTIONS,
                        help="Required for JSON scenes. DL3DV official loader uses c2w_xyzw; Re10k still needs independent confirmation.")
    parser.add_argument("--waymo-pose-convention", choices=["c2w", "w2c"], default="c2w")
    parser.add_argument("--scenes", choices=SCENES, nargs="+", default=list(SCENES))
    args = parser.parse_args()
    if args.archive:
        convert_archive(args.archive, args.output, args.json_pose_convention,
                        args.waymo_pose_convention, args.scenes, image_mode=args.image_mode)
    else:
        convert_directory(args.input_root, args.output, args.json_pose_convention,
                          args.waymo_pose_convention, args.scenes, image_mode=args.image_mode)


if __name__ == "__main__":
    main()
