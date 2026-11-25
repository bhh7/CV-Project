"""Offline, frozen-weight wrapper for the official GeoQuery image refiner.

The upstream files stay unchanged.  The caller must render a target with the
same intrinsics and pixel dimensions as its selected real reference, since the
released GeoQuery model accepts a single shared intrinsic matrix.  Estimated
world-to-camera poses are converted to the camera-to-world convention required
by its public ``sample`` method.  No reference/test camera is estimated here.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
import importlib.util
from pathlib import Path
import re
import sys
from types import SimpleNamespace


BASE_MODEL_ID = "stabilityai/sd-turbo"
GEOQUERY_REVISION = "8439c4ffdf87783c9dbc29329c72df77ab13e01d"


def _sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextmanager
def _source_path(source):
    previous = sys.path.copy()
    # Several upstream modules use absolute sibling imports.
    sys.path[:0] = [str(source / "src"), str(source)]
    try:
        yield
    finally:
        sys.path[:] = previous


def _local_loader(loader, base):
    """Preserve the real class while replacing only its exposed loader alias."""
    def from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
        if str(pretrained_model_name_or_path) != BASE_MODEL_ID:
            raise ValueError("GeoQuery requested an unapproved base model")
        if kwargs.get("local_files_only") is False:
            raise ValueError("Network model loading is forbidden")
        if kwargs.get("trust_remote_code"):
            raise ValueError("Remote model code is forbidden")
        kwargs["local_files_only"] = True
        return loader.from_pretrained(str(base), *args, **kwargs)
    return SimpleNamespace(from_pretrained=from_pretrained)


class _SafeTorch:
    """Module-local torch proxy; never changes global torch.load behavior."""
    def __init__(self, torch, checkpoint):
        self._torch, self._checkpoint = torch, checkpoint

    def __getattr__(self, name):
        return getattr(self._torch, name)

    def load(self, file, *args, **kwargs):
        if not isinstance(file, (str, Path)) or Path(file).resolve() != self._checkpoint:
            raise ValueError("GeoQuery attempted to load an unexpected checkpoint")
        if kwargs.get("weights_only") is False:
            raise ValueError("Unsafe checkpoint unpickling is forbidden")
        kwargs["weights_only"] = True
        payload = self._torch.load(file, *args, **kwargs)
        required = {"state_dict_unet", "state_dict_vae", "state_dict_geo_modules",
                    "rank_vae", "vae_lora_target_modules"}
        if not isinstance(payload, dict) or not required.issubset(payload):
            raise ValueError("Checkpoint lacks pretrained GeoQuery/UNet/VAE state")
        for key in ("state_dict_unet", "state_dict_vae", "state_dict_geo_modules"):
            if not isinstance(payload[key], dict) or not payload[key]:
                raise ValueError(f"Checkpoint has empty or invalid {key}")
        return payload


class FrozenGeoQuery:
    """Load official GeoQuery without any implicit model download or training.

    ``base_model_dir`` is an already downloaded, revision-frozen diffusers
    SD-Turbo directory, not a repository identifier.  Supply the checkpoint's
    published/frozen SHA256 through ``expected_checkpoint_sha256`` whenever it
    is known; a mismatch fails before deserialization.  Its actual digest and
    the source-file digests are always returned with generation metadata.
    """

    def __init__(self, source_dir, base_model_dir, checkpoint, *,
                 expected_checkpoint_sha256=None, neighborhood_size=3,
                 low_res_only=True):
        self.source = Path(source_dir).expanduser().resolve(strict=True)
        self.base = Path(base_model_dir).expanduser().resolve(strict=True)
        self.checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        if not self.source.is_dir() or not self.base.is_dir() or not self.checkpoint.is_file():
            raise ValueError("Source/base model must be directories and checkpoint a file")
        if neighborhood_size != 3 or not low_res_only:
            raise ValueError("Released win3_down1 checkpoint requires window=3, low_res_only=True")
        if expected_checkpoint_sha256 is not None:
            expected_checkpoint_sha256 = str(expected_checkpoint_sha256).lower()
            if not re.fullmatch(r"[0-9a-f]{64}", expected_checkpoint_sha256):
                raise ValueError("Expected checkpoint SHA256 must be 64 hexadecimal characters")
        self.checkpoint_sha256 = _sha256(self.checkpoint)
        if (expected_checkpoint_sha256 is not None
                and self.checkpoint_sha256 != expected_checkpoint_sha256):
            raise ValueError("Frozen GeoQuery checkpoint SHA256 mismatch")
        self.expected_checkpoint_sha256 = expected_checkpoint_sha256
        for folder in ("tokenizer", "text_encoder", "scheduler", "vae", "unet"):
            if not (self.base / folder).is_dir():
                raise FileNotFoundError(f"Incomplete offline base model: missing {folder}")
        model_file = self.source / "src" / "model.py"
        if not model_file.is_file():
            raise FileNotFoundError(model_file)
        self.source_sha256 = {
            p.relative_to(self.source).as_posix(): _sha256(p)
            for p in sorted((self.source / "src").glob("*.py"))
        }

        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Frozen GeoQuery requires a CUDA GPU")
        self._torch = torch
        self.device_index = torch.cuda.current_device()
        module_name = "_part3_official_geoquery_" + self.source_sha256["src/model.py"][:16]
        with _source_path(self.source):
            existing = sys.modules.get("geoquery_unet")
            if existing is not None:
                origin = getattr(existing, "__file__", None)
                if origin is None or Path(origin).resolve() != self.source / "src" / "geoquery_unet.py":
                    raise RuntimeError("A different geoquery_unet module is already imported")
            unet_module = importlib.import_module("geoquery_unet")
            spec = importlib.util.spec_from_file_location(module_name, model_file)
            if spec is None or spec.loader is None:
                raise ImportError("Cannot import the frozen GeoQuery model source")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            # Patch aliases in our isolated module, not shared transformer or
            # diffusers classes.  All five hardcoded HF loads resolve locally.
            for name in ("AutoTokenizer", "CLIPTextModel", "AutoencoderKL", "DDPMScheduler"):
                setattr(module, name, _local_loader(getattr(module, name), self.base))
            module.torch = _SafeTorch(torch, self.checkpoint)
            unet_class = unet_module.UNet2DConditionModel
            unet_module.UNet2DConditionModel = _local_loader(unet_class, self.base)
            try:
                with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                    self.model = module.GeoQuery(
                        pretrained_path=str(self.checkpoint), timestep=199,
                        neighborhood_size=neighborhood_size, low_res_only=low_res_only,
                    )
            finally:
                unet_module.UNet2DConditionModel = unet_class
            self.model.float().eval()
            self.model.set_eval()
            self.model.requires_grad_(False)
        self.module = module
        if any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("GeoQuery refiner unexpectedly has trainable parameters")
        if any(p.is_floating_point() and p.dtype != torch.float32
               for p in self.model.parameters()):
            raise RuntimeError("GeoQuery parameters are not uniformly float32")

    def restore(self, target_pil, reference_pil, depth, K, w2c_ref, w2c_target, *, seed=0):
        """Return ``(RGB_PIL, metadata)`` for a rendered training-only target.

        Depth is estimated positive camera-Z in the reference/model coordinate
        scale.  Zero marks unknown depth.  The caller owns the shared-K choice;
        target/reference image sizes must already match and be multiples of 8.
        """
        import numpy as np

        if target_pil.mode != "RGB" or reference_pil.mode != "RGB":
            raise ValueError("GeoQuery requires full RGB target/reference images")
        if target_pil.size != reference_pil.size:
            raise ValueError("Target and reference must have identical pixel dimensions")
        width, height = target_pil.size
        if width < 8 or height < 8 or width % 8 or height % 8:
            raise ValueError("Generation dimensions must be positive multiples of eight")
        depth = np.asarray(depth, dtype=np.float32)
        K = np.asarray(K, dtype=np.float32)
        if depth.shape != (height, width):
            raise ValueError("Reference depth dimensions differ from the reference RGB")
        if not np.isfinite(depth).all() or (depth < 0).any() or not (depth > 0).any():
            raise ValueError("Depth must be finite, nonnegative, with some positive support")
        if (K.shape != (3, 3) or not np.isfinite(K).all()
                or K[0, 0] <= 0 or K[1, 1] <= 0
                or not np.allclose(K[2], [0, 0, 1], atol=1e-6)):
            raise ValueError("Invalid shared pinhole intrinsics")
        camera_to_world = []
        for pose in (w2c_ref, w2c_target):
            pose = np.asarray(pose, dtype=np.float64)
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError("Camera poses must be finite world-to-camera 4x4 matrices")
            rotation = pose[:3, :3]
            if (not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
                    or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-3)
                    or not np.isclose(np.linalg.det(rotation), 1, atol=1e-3)):
                raise ValueError("Camera pose is not a rigid OpenCV transform")
            camera_to_world.append(np.linalg.inv(pose).astype(np.float32))
        if not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("Seed must be an integer in [0, 2**63)")

        torch = self._torch
        previous_benchmark = torch.backends.cudnn.benchmark
        previous_deterministic = torch.backends.cudnn.deterministic
        previous_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            with (_source_path(self.source),
                  torch.random.fork_rng(devices=[self.device_index]),
                  torch.inference_mode(),
                  torch.autocast(device_type="cuda", enabled=False)):
                torch.manual_seed(seed)
                torch.cuda.manual_seed(seed)
                result, elapsed = self.model.sample(
                    target_pil, reference_pil, np.ascontiguousarray(depth),
                    np.ascontiguousarray(K), camera_to_world[0], camera_to_world[1],
                    prompt="remove degradation",
                )
        finally:
            torch.backends.cudnn.benchmark = previous_benchmark
            torch.backends.cudnn.deterministic = previous_deterministic
            torch.backends.cuda.matmul.allow_tf32 = previous_matmul_tf32
            torch.backends.cudnn.allow_tf32 = previous_cudnn_tf32
        if result.mode != "RGB" or result.size != target_pil.size:
            raise RuntimeError("GeoQuery output changed RGB mode or generation resolution")
        return result, {
            "method": "official_geoquery_win3_down1",
            "source_revision": GEOQUERY_REVISION,
            "source_file_sha256": self.source_sha256,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_expected_sha256": self.expected_checkpoint_sha256,
            "checkpoint_sha256_verified": self.expected_checkpoint_sha256 is not None,
            "checkpoint_weights_only": True,
            "base_model_id": BASE_MODEL_ID,
            "base_model_directory": str(self.base),
            "local_files_only": True,
            "generation_size_wh": [width, height],
            "reference_depth_positive_fraction": float((depth > 0).mean()),
            "pose_input_convention": "OpenCV world-to-camera; internally inverted to c2w",
            "shared_intrinsics": K.tolist(),
            "seed": seed,
            "precision": "float32; autocast/TF32 disabled",
            "elapsed_refiner_seconds": float(elapsed),
            "upstream_model_files_edited": False,
        }
