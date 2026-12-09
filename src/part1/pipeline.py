"""Dataset preparation, initialization orchestration, training, and evidence tables.

Only reference cameras are used for alignment/evaluation; reference geometry is
never copied into an experiment. Input photos must already be undistorted.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from .geometry import (read_model, write_model_text, validate_pinhole,
                       camera_centers, fit_sim3, transform_model,
                       matrix_to_quaternion, pose_metrics)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run(command, log=None, cwd=None, overwrite=True):
    """Stream output; failures stop the experiment, with the command preserved."""
    command = list(map(str, command))
    print(subprocess.list2cmdline(command), flush=True)
    started = time.perf_counter()
    if log is None:
        subprocess.run(command, check=True, cwd=cwd)
    else:
        log = Path(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w" if overwrite else "x", encoding="utf-8") as f:
            f.write(json.dumps(command) + "\n")
            f.flush()
            p = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace", bufsize=1)
            try:
                for line in p.stdout:
                    print(line, end="", flush=True)
                    f.write(line)
                    f.flush()
                code = p.wait()
            except BaseException:
                p.terminate()
                p.wait()
                raise
            if code:
                raise subprocess.CalledProcessError(code, command)
    return time.perf_counter() - started


def image_names(folder):
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    return sorted(p.name for p in Path(folder).iterdir() if p.suffix in exts and p.is_file())


def copy_images(source, target, names, mode="copy"):
    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        if mode == "symlink":
            (target / name).symlink_to((source / name).resolve())
        elif mode == "hardlink":
            os.link(source / name, target / name)
        elif mode == "copy":
            shutil.copy2(source / name, target / name)
        else:
            raise ValueError(f"Unsupported image mode: {mode}")


def verify_images(folder, names, fingerprints):
    for name in names:
        actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if actual != fingerprints[name]:
            raise ValueError(f"{name}: Image content differs from the frozen manifest.")


def prepare(args):
    scene, images = args.scene.resolve(), args.images.resolve()
    if (scene / "manifest.json").exists():
        raise FileExistsError("Scene already exists. Use a new --scene for a different protocol to preserve prior experiments.")
    if args.holdout < 2:
        raise ValueError("holdout must be >= 2")
    reference = read_model(args.reference)
    validate_pinhole(reference)
    names = image_names(images)
    if len(names) < 6:
        raise ValueError("At least six images are required. Formal Part 1 runs use the complete dense sequence.")
    ref_by_name = {i["name"]: i for i in reference["images"].values()}
    if len(ref_by_name) != len(reference["images"]):
        raise ValueError("duplicate reference image names")
    if set(names) - set(ref_by_name):
        raise ValueError(f"Reference cameras are missing images: {sorted(set(names)-set(ref_by_name))[:10]}")
    fingerprints = {}
    for name in names:
        cam = reference["cameras"][ref_by_name[name]["camera_id"]]
        with Image.open(images / name) as im:
            if im.size != (cam["width"], cam["height"]):
                raise ValueError(f"{name}: Image dimensions do not match reference K. Rescale K correctly or use the matching images.")
        fingerprints[name] = hashlib.sha256((images / name).read_bytes()).hexdigest()
    test = names[::args.holdout]
    train = [n for n in names if n not in set(test)]
    # Store reference poses, never its full-data point cloud.
    reference["points3D"] = {}
    for i in reference["images"].values():
        i["xys"], i["point3D_ids"] = np.empty((0, 2)), np.empty(0, dtype=np.int64)
    write_model_text(reference, scene / "reference")
    mode = getattr(args, "image_mode", "copy")
    copy_images(images, scene / "train/images", train, mode=mode)
    save_json(scene / "manifest.json", {
        "schema": 1, "source_images": str(images), "reference_source": str(args.reference.resolve()),
        "reference_kind": args.reference_kind, "train": train, "test": test,
        "image_mode": mode,
        "all": names, "holdout": args.holdout, "sha256": fingerprints,
        "protocol": "train-only initialization; Sim3 from train cameras; fixed reference test cameras",
    })
    print(f"Prepared {len(train)} train / {len(test)} test in {scene}")


def colmap(args):
    scene = args.scene.resolve()
    m = load_json(scene / "manifest.json")
    if image_names(scene / "train/images") != m["train"]:
        raise ValueError("train image directory differs from manifest")
    verify_images(scene / "train/images", m["train"], m["sha256"])
    dest = scene / "colmap"
    if dest.exists():
        raise FileExistsError("COLMAP directory already exists. Preserve failure logs and retry in a new scene or archive that directory first.")
    dest.mkdir(parents=True)
    sparse = dest / "raw_sparse"
    sparse.mkdir()
    binary = args.colmap_bin
    # COLMAP renamed SIFT options in recent versions; probe the installed CLI.
    def option(command, modern, legacy):
        p = subprocess.run([binary, command, "-h"], capture_output=True, text=True)
        return modern if modern in p.stdout + p.stderr else legacy
    extractor_gpu = option("feature_extractor", "FeatureExtraction.use_gpu", "SiftExtraction.use_gpu")
    matcher_gpu = option("exhaustive_matcher", "FeatureMatching.use_gpu", "SiftMatching.use_gpu")
    extraction_threads = option("feature_extractor", "FeatureExtraction.num_threads", "SiftExtraction.num_threads")
    matching_threads = option("exhaustive_matcher", "FeatureMatching.num_threads", "SiftMatching.num_threads")
    threads = getattr(args, "threads", 4)
    started = time.perf_counter()
    run([binary, "feature_extractor", "--database_path", dest / "database.db",
         "--image_path", scene / "train/images", "--ImageReader.camera_model", "PINHOLE",
         "--ImageReader.single_camera", int(args.single_camera), f"--{extractor_gpu}", int(args.use_gpu),
         f"--{extraction_threads}", threads],
        dest / "feature.log")
    run([binary, "exhaustive_matcher", "--database_path", dest / "database.db",
         f"--{matcher_gpu}", int(args.use_gpu), f"--{matching_threads}", threads], dest / "matching.log")
    run([binary, "mapper", "--database_path", dest / "database.db", "--image_path", scene / "train/images",
         "--output_path", sparse, "--Mapper.num_threads", threads], dest / "mapping.log")
    candidates = [(read_model(p), p) for p in sparse.iterdir() if p.is_dir()]
    if not candidates:
        raise RuntimeError("COLMAP did not reconstruct a model")
    model, source = max(candidates, key=lambda x: len(x[0]["images"]))
    registered = {i["name"] for i in model["images"].values()}
    missing = set(m["train"]) - registered
    if missing:
        raise RuntimeError(f"COLMAP failed to register {len(missing)} training views. The data protocol must not change silently: {sorted(missing)[:10]}")
    write_model_text(model, dest / "sparse/0")
    version = subprocess.run([binary, "-h"], capture_output=True, text=True)
    save_json(dest / "initialization.json", {"method": "colmap", "initialization_seconds": time.perf_counter()-started,
              "selected_model": str(source), "registered": len(registered), "colmap_version": version.stdout[:2000]})


def npz_model(path, images):
    model = {"cameras": {}, "images": {}, "points3D": {}}
    with np.load(path, allow_pickle=False) as a:
        names, poses, intr = a["names"].tolist(), a["w2c"], a["intrinsics"]
        if len(names) != len(set(names)) or poses.shape != (len(names), 4, 4) or intr.shape != (len(names), 3, 3):
            raise ValueError("Invalid foundation NPZ camera arrays")
        for idx, (name, pose, k) in enumerate(zip(names, poses, intr), 1):
            with Image.open(images / name) as im:
                w, h = im.size
            if not np.isfinite(pose).all() or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
                raise ValueError("Non-finite or invalid predicted camera")
            if not np.allclose(pose[3], [0, 0, 0, 1]) or not np.allclose(k[2], [0, 0, 1]):
                raise ValueError("Invalid homogeneous camera matrix")
            if not np.allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-3) or np.linalg.det(pose[:3, :3]) < 0:
                raise ValueError("Invalid camera rotation")
            if not np.allclose(k[0, 1], 0, atol=1e-5):
                raise ValueError("Nonzero camera skew unsupported")
            model["cameras"][idx] = dict(id=idx, model="PINHOLE", width=w, height=h,
                params=np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2]]))
            model["images"][idx] = dict(id=idx, qvec=matrix_to_quaternion(pose[:3, :3]),
                tvec=pose[:3, 3], camera_id=idx, name=name, xys=np.empty((0, 2)), point3D_ids=np.empty(0, dtype=np.int64))
        points, colors = a["points"], a["colors"]
        if points.shape != colors.shape or points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Invalid foundation NPZ point arrays")
        for idx, (xyz, rgb) in enumerate(zip(points, colors), 1):
            model["points3D"][idx] = dict(id=idx, xyz=xyz, rgb=rgb.astype(np.uint8), error=0.,
                image_ids=np.empty(0, dtype=np.int32), point2D_idxs=np.empty(0, dtype=np.int32))
    return model


def assemble(args):
    scene = args.scene.resolve()
    m = load_json(scene / "manifest.json")
    verify_images(Path(m["source_images"]), m["all"], m["sha256"])
    verify_images(scene / "train/images", m["train"], m["sha256"])
    reference = read_model(scene / "reference")
    estimated = npz_model(args.model, scene / "train/images") if args.model.suffix == ".npz" else read_model(args.model)
    validate_pinhole(estimated)
    by_name = {i["name"]: i for i in estimated["images"].values()}
    if set(by_name) != set(m["train"]):
        raise ValueError("Initialization cameras must exactly match training images, with no test images or missing frames.")
    initialization = scene / "colmap/initialization.json" if args.method == "colmap" else args.model.with_suffix(".json")
    if initialization.exists():
        init_meta = load_json(initialization)
        if "method" in init_meta and init_meta["method"] != args.method:
            raise ValueError("Initialization metadata method differs from the requested branch.")
    ec, rc = camera_centers(estimated), camera_centers(reference)
    scale, rotation, translation = fit_sim3(np.array([ec[n] for n in m["train"]]),
                                           np.array([rc[n] for n in m["train"]]))
    metrics = pose_metrics(estimated, reference, names=m["train"])
    aligned = transform_model(estimated, scale, rotation, translation)
    points = list(aligned["points3D"].values())
    if not points:
        raise ValueError("Initialization point cloud is empty")
    if args.max_points <= 0:
        raise ValueError("max_points must be positive")
    if len(points) > args.max_points:
        choices = np.sort(np.random.default_rng(args.seed).choice(len(points), args.max_points, replace=False))
        points = [points[i] for i in choices]
    merged = {"cameras": {}, "images": {}, "points3D": {}}
    aligned_by_name = {i["name"]: i for i in aligned["images"].values()}
    ref_by_name = {i["name"]: i for i in reference["images"].values()}
    # Unique per-view IDs avoid collisions between estimated and reference models.
    for idx, name in enumerate(m["all"], 1):
        src = aligned if name in aligned_by_name else reference
        image = copy.deepcopy(aligned_by_name.get(name, ref_by_name[name]))
        cam = copy.deepcopy(src["cameras"][image["camera_id"]])
        image.update(id=idx, camera_id=idx, xys=np.empty((0, 2)), point3D_ids=np.empty(0, dtype=np.int64))
        cam["id"] = idx
        merged["images"][idx], merged["cameras"][idx] = image, cam
    for idx, point in enumerate(points, 1):
        point = copy.deepcopy(point)
        point.update(id=idx, image_ids=np.empty(0, dtype=np.int32), point2D_idxs=np.empty(0, dtype=np.int32))
        merged["points3D"][idx] = point
    dest = scene / "prepared" / args.method
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing initialization: {dest}")
    write_model_text(merged, dest / "sparse/0")
    # Keep all photometric targets identical to the original reference image set.
    copy_images(Path(m["source_images"]), dest / "images", m["all"], mode=m.get("image_mode", "copy"))
    shutil.copy2(scene / "manifest.json", dest / "manifest.json")
    save_json(dest / "pose_metrics.json", metrics)
    save_json(dest / "alignment.json", {"scale": scale, "rotation": rotation.tolist(),
              "translation": translation.tolist(), "fitted_on": "train cameras only", "initial_points": len(points),
              "point_budget": args.max_points, "seed": args.seed})
    if initialization.exists():
        shutil.copy2(initialization, dest / "initialization.json")
    print(f"Assembled {args.method}: {len(points)} train-derived points; reference test cameras fixed.")


def restart_blockers(dest):
    """A restart must never discard a recoverable or evaluated training state."""
    return sorted(path.relative_to(dest).as_posix() for path in dest.rglob("*")
                  if path.is_file() and
                  ((path.name.startswith("chkpnt") and path.suffix == ".pth")
                   or path.suffix == ".ply" or path.name in {"results.json", "per_view.json"}
                   or "test" in path.relative_to(dest).parts
                   or "renders" in path.relative_to(dest).parts))


def archive_failed_run(dest, attempt):
    """Move every old output into a new immutable attempt folder; delete none."""
    history = dest / "history"
    archive = history / f"attempt_{attempt - 1:04d}"
    archive.mkdir(parents=True, exist_ok=False)
    for path in sorted(dest.iterdir()):
        if path != history:
            path.rename(archive / path.name)
    return archive.relative_to(dest).as_posix()


def train(args):
    scene, gs = args.scene.resolve(), args.gs_repo.resolve()
    prepared = scene / "prepared" / args.method
    if not (prepared / "manifest.json").exists():
        raise FileNotFoundError(f"Run assemble first: {prepared}")
    manifest = load_json(prepared / "manifest.json")
    verify_images(prepared / "images", manifest["all"], manifest["sha256"])
    schedule = sorted({i for i in [1000, 3000, 7000, 15000, args.iterations] if i <= args.iterations})
    if args.iterations < 1:
        raise ValueError("iterations must be positive")
    # Check all backend entry points before recording a new training attempt.
    # Missing backend files caused a real pre-step failure in the first queue.
    for name in ["train.py", "render.py", "metrics.py"]:
        if not (gs / name).is_file():
            raise FileNotFoundError(f"Missing Gaussian Splatting backend entry: {gs / name}")
    restart = getattr(args, "restart_failed", False)
    if restart and args.start_checkpoint:
        raise ValueError("--restart-failed and --start-checkpoint are mutually exclusive")
    dest = scene / "runs" / args.method
    previous = None
    if (dest / "run.json").exists():
        previous = load_json(dest / "run.json")
        if previous["status"] == "complete" or not (args.start_checkpoint or restart):
            raise FileExistsError("run.json already exists. Resume a failed run with --start-checkpoint or use a new scene.")
        if restart and previous.get("status") != "failed":
            raise ValueError("--restart-failed requires a recorded failed run")
        if previous["iterations"] != args.iterations or previous["resolution"] != args.resolution:
            raise ValueError("Resuming requires the original training configuration.")
        if restart and (blockers := restart_blockers(dest)):
            raise FileExistsError("Refusing automatic restart: recoverable or evaluated outputs exist: "
                                  + ", ".join(blockers[:5]))
    elif restart:
        raise FileNotFoundError("--restart-failed requires an existing failed run.json")
    dest.mkdir(parents=True, exist_ok=True)
    entry = Path(__file__).with_name("gs_entry.py")
    command = [sys.executable, entry, "--gs-repo", gs, "--script", "train.py", "--",
        "-s", prepared, "-m", dest, "--eval", "--iterations", args.iterations,
        "-r", args.resolution, "--data_device", "cpu", "--disable_viewer",
        "--test_iterations", *schedule, "--save_iterations", *schedule,
        "--checkpoint_iterations", *schedule]
    if args.start_checkpoint:
        command += ["--start_checkpoint", args.start_checkpoint.resolve()]
    sha = subprocess.run(["git", "-C", str(gs), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    info = {"status": "running", "method": args.method, "gs_commit": sha, "iterations": args.iterations,
            "resolution": args.resolution, "schedule": schedule, "command": list(map(str, command)),
            "protocol": load_json(scene / "manifest.json")["protocol"]}
    attempt = len(previous.get("previous_attempts", [])) + 1 if previous else 0
    if previous:
        info["previous_attempts"] = previous.get("previous_attempts", []) + [{k:v for k,v in previous.items() if k != "previous_attempts"}]
    suffix = f"_{'restart' if restart else 'resume'}{attempt}" if attempt else ""
    if restart:
        info["restart_history"] = archive_failed_run(dest, attempt)
        info["retry_kind"] = "restart_failed_without_recoverable_outputs"
    # Every attempt gets distinct log names. An orphaned log is also evidence
    # and must not be silently replaced when its run.json is missing.
    log_names = [f"training{suffix}.log", f"metrics{suffix}.log"]
    log_names += [f"render_{iteration}{suffix}.log" for iteration in schedule]
    if any((dest / name).exists() for name in log_names):
        raise FileExistsError("Training attempt log already exists; refusing to overwrite evidence")
    save_json(dest / "run.json", info)
    started = time.perf_counter()
    try:
        info["training_seconds"] = run(command, dest / f"training{suffix}.log", cwd=gs, overwrite=False)
        if previous and not restart:
            info["training_seconds"] += previous.get("training_seconds", 0)
        for iteration in schedule:
            run([sys.executable, entry, "--gs-repo", gs, "--script", "render.py", "--",
                 "-m", dest, "-s", prepared, "--eval", "--iteration", iteration, "--skip_train"],
                 dest / f"render_{iteration}{suffix}.log", cwd=gs, overwrite=False)
        run([sys.executable, gs / "metrics.py", "-m", dest], dest / f"metrics{suffix}.log", cwd=gs, overwrite=False)
        results = load_json(dest / "results.json")
        for iteration in schedule:
            values = results[f"ours_{iteration}"]
            if not all(np.isfinite(values[k]) for k in ["PSNR", "SSIM", "LPIPS"]):
                raise ValueError("Non-finite rendering metrics")
        info["status"] = "complete"
    except BaseException as e:
        info.update(status="failed", error=str(e))
        if "training_seconds" not in info:
            info["training_seconds"] = time.perf_counter() - started + (0 if restart else (previous or {}).get("training_seconds", 0))
        raise
    finally:
        info["train_render_metrics_seconds"] = time.perf_counter() - started
        save_json(dest / "run.json", info)


def summarize(args):
    scene = args.scene.resolve()
    out = scene / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for method in ["colmap", "vggt", "omega"]:
        prep, dest = scene / "prepared" / method, scene / "runs" / method
        meta = load_json(dest / "run.json") if (dest / "run.json").exists() else {}
        pose = load_json(prep / "pose_metrics.json") if (prep / "pose_metrics.json").exists() else {}
        init = load_json(prep / "initialization.json") if (prep / "initialization.json").exists() else {}
        result = load_json(dest / "results.json") if (dest / "results.json").exists() else {}
        if not result:
            rows.append(dict(method=method, status=meta.get("status", "not_run")))
        for key, values in result.items():
            row = dict(method=method, status=meta.get("status", "unknown"), iteration=int(key.split("_")[-1]),
                PSNR=values["PSNR"], SSIM=values["SSIM"], LPIPS=values["LPIPS"],
                initialization_seconds=init.get("initialization_seconds"), training_seconds=meta.get("training_seconds"),
                ATE_RMSE=pose.get("ate_rmse"), rotation_mean_deg=pose.get("rotation_mean_deg"),
                pose_reference=load_json(scene / "manifest.json")["reference_kind"])
            rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    save_json(out / "comparison.json", rows)
    # Same held-out names appear in same order across methods.
    completed = []
    for method in ["colmap", "vggt", "omega"]:
        dest = scene / "runs" / method
        if not (dest / "results.json").exists():
            continue
        last = max(int(x.split("_")[-1]) for x in load_json(dest / "results.json"))
        completed.append((method, last, dest / "test" / f"ours_{last}"))
    if completed:
        filenames = sorted((completed[0][2] / "renders").glob("*.png"))[:4]
        columns = len(completed)+1
        canvas = Image.new("RGB", (360*columns, 270*len(filenames)), "white")
        draw = ImageDraw.Draw(canvas)
        for row, file in enumerate(filenames):
            targets = [("GT", completed[0][2] / "gt" / file.name)]
            targets += [(f"{method} @ {iteration}", folder / "renders" / file.name)
                        for method, iteration, folder in completed]
            for column, (label, path) in enumerate(targets):
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    im.thumbnail((360, 240))
                    canvas.paste(im, (column*360, row*270+25))
                draw.text((column*360+5, row*270+5), f"{label} | view {file.stem}", fill="black")
        if filenames:
            canvas.save(out / "render_comparison.jpg")
    # SVG is a portable standalone figure, including only actual measured points.
    valid = [r for r in rows if "PSNR" in r]
    if valid:
        import html
        xmin, xmax = 0, max(r["iteration"] for r in valid)
        ymin, ymax = min(r["PSNR"] for r in valid)-1, max(r["PSNR"] for r in valid)+1
        svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="700" height="400" viewBox="0 0 700 400">',
               '<rect width="700" height="400" fill="white"/>',
               '<path d="M70 30V340H660" stroke="black" fill="none"/>',
               '<text x="280" y="385">Iteration</text><text x="5" y="20">Test PSNR (dB)</text>']
        for method, color in zip(["colmap", "vggt", "omega"], ["#1565c0", "#d84315", "#2e7d32"]):
            points = sorted([r for r in valid if r["method"] == method], key=lambda r:r["iteration"])
            coords = [(70+590*r["iteration"]/xmax, 340-300*(r["PSNR"]-ymin)/(ymax-ymin)) for r in points]
            if coords:
                svg.append(f'<polyline points="{" ".join(f"{x},{y}" for x,y in coords)}" fill="none" stroke="{color}"/>')
                for (x,y), row in zip(coords, points):
                    svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/><text x="{x-15}" y="{y-9}" font-size="11">{row["PSNR"]:.2f}</text>')
                svg.append(f'<text x="{100+180*["colmap","vggt","omega"].index(method)}" y="25" fill="{color}">{html.escape(method)}</text>')
        svg += [f'<text x="60" y="360">0</text><text x="620" y="360">{xmax}</text>', '</svg>']
        (out / "convergence.svg").write_text("\n".join(svg), encoding="utf-8")
    print(out)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--images", type=Path, required=True)
    a.add_argument("--reference", type=Path, required=True)
    a.add_argument("--scene", type=Path, required=True)
    a.add_argument("--reference-kind", choices=["ground_truth", "sfm_proxy", "provided_reference"], default="sfm_proxy")
    a.add_argument("--holdout", type=int, default=8)
    a.add_argument("--image-mode", choices=["copy", "symlink", "hardlink"], default="copy",
                   help="Use symlink on a shared server to avoid duplicating input images")
    a.set_defaults(func=prepare)
    a = sub.add_parser("colmap")
    a.add_argument("--scene", type=Path, required=True)
    a.add_argument("--colmap-bin", default="colmap")
    a.add_argument("--single-camera", action="store_true", help="Only use for truly shared intrinsics")
    a.add_argument("--use-gpu", action="store_true")
    a.add_argument("--threads", type=int, default=4)
    a.set_defaults(func=colmap)
    a = sub.add_parser("assemble")
    a.add_argument("--scene", type=Path, required=True)
    a.add_argument("--method", choices=["colmap", "vggt", "omega"], required=True)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--max-points", type=int, default=100000)
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(func=assemble)
    a = sub.add_parser("train")
    a.add_argument("--scene", type=Path, required=True)
    a.add_argument("--method", choices=["colmap", "vggt", "omega"], required=True)
    a.add_argument("--gs-repo", type=Path, required=True)
    a.add_argument("--iterations", type=int, default=30000)
    a.add_argument("--resolution", type=int, default=1)
    recovery = a.add_mutually_exclusive_group()
    recovery.add_argument("--start-checkpoint", type=Path)
    recovery.add_argument("--restart-failed", action="store_true",
                          help="Restart a failed attempt only when no recoverable/evaluated outputs exist")
    a.set_defaults(func=train)
    a = sub.add_parser("summarize")
    a.add_argument("--scene", type=Path, required=True)
    a.set_defaults(func=summarize)
    args = p.parse_args()
    args.func(args)
