"""Read-only, fixed-protocol evaluation of explicitly supplied i3dgs stages.

Reference cameras enter this program only, never reconstruction or continuation.
Outputs are evaluation PNGs and machine-readable audit/metric artifacts.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')


def model_hashes(path):
    return {name: sha(path / name) for name in ['hierarchy.ply', 'metadata.json']}


def sim3(x, y):
    assert x.shape == y.shape and len(x) >= 3
    mx, my = x.mean(0), y.mean(0)
    a, b = x-mx, y-my
    u, singular, vt = np.linalg.svd(b.T @ a / len(x))
    signs = np.ones(3)
    signs[-1] = np.linalg.det(u @ vt)
    q = u @ np.diag(signs) @ vt
    variance = np.mean(np.sum(a*a, axis=1))
    assert variance > 1e-12
    s = float(np.sum(singular*signs)/variance)
    assert s > 0
    return s, q, my-s*(q @ mx)


def centers(rts):
    return np.asarray([-rt[:3, :3].T @ rt[:3, 3] for rt in rts])


def image_rt(image):
    from dataloaders.read_write_model import qvec2rotmat
    rt = np.eye(4)
    rt[:3, :3] = qvec2rotmat(image.qvec)
    rt[:3, 3] = image.tvec
    return rt


def camera_k(camera):
    if camera.model == 'PINHOLE':
        fx, fy, cx, cy = camera.params
    elif camera.model == 'SIMPLE_PINHOLE':
        fx, cx, cy = camera.params
        fy = fx
    else:
        raise ValueError('Expected prepared pinhole camera, got '+camera.model)
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]], dtype=np.float64)


def projection(k, width, height, near=.01, far=10000.):
    p = np.zeros((4, 4), dtype=np.float64)
    p[0, 0], p[1, 1] = 2*k[0, 0]/width, 2*k[1, 1]/height
    p[0, 2], p[1, 2] = (2*k[0, 2]+1)/width-1, (2*k[1, 2]+1)/height-1
    p[2, 2], p[2, 3], p[3, 2] = far/(far-near), -far*near/(far-near), 1
    return p


def geometry_checks():
    rng = np.random.default_rng(37)
    x = rng.normal(size=(30, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 2] *= -1
    s, t = 2.7, np.array([.3, -2., 4.])
    y = s*x@q.T+t
    ss, qq, tt = sim3(x, y)
    assert abs(ss-s) < 1e-12 and np.allclose(q, qq) and np.allclose(t, tt)
    k = np.array([[541., 0, 307.3], [0, 499., 211.7], [0, 0, 1.]])
    xyz = rng.normal(size=(30, 3)); xyz[:, 2] = np.abs(xyz[:, 2])+2
    clip = np.column_stack([xyz, np.ones(len(xyz))])@projection(k, 640, 480).T
    pixels = ((clip[:, :2]/clip[:, 3, None]+1)*[640, 480]-1)/2
    direct = xyz@k.T
    assert np.max(np.abs(pixels-direct[:, :2]/direct[:, 2, None])) < 1e-10
    c_ref = np.array([2., 1., 5.]); c_pred = q.T@(c_ref-t)/s
    assert np.allclose(y-c_ref, s*((x-c_pred)@q.T))
    return dict(sim3='passed', exact_intrinsic_projection='passed', inverse_camera_transform='passed')


def align(metadata, scene, variant, ref):
    names = [kf['info']['name'] for kf in metadata['keyframes']]
    assert len(names) == len(set(names)), 'Duplicate saved camera names'
    assert set(names) <= set(scene[variant])
    assert not set(names) & set(scene['test'])
    assert all(n in ref for n in names)
    pred_rt = np.asarray([kf['Rt'] for kf in metadata['keyframes']], dtype=np.float64)
    ref_rt = np.asarray([image_rt(ref[n]) for n in names])
    assert np.isfinite(pred_rt).all()
    pred, target = centers(pred_rt), centers(ref_rt)
    s, q, t = sim3(pred, target)
    aligned = s*pred@q.T+t
    errors = np.linalg.norm(aligned-target, axis=1)
    spectra = [np.linalg.svd(z-z.mean(0), compute_uv=False) for z in [pred, target]]
    near_collinear = bool(min(z[1]/z[0] for z in spectra) < 1e-3)
    rot = pred_rt[:, :3, :3]@q.T
    angle = np.degrees(np.arccos(np.clip((np.trace(rot@ref_rt[:, :3, :3].transpose(0, 2, 1), axis1=1, axis2=2)-1)/2, -1, 1)))
    pair_errors = []
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            a = pred_rt[i, :3, :3]@pred_rt[j, :3, :3].T
            b = ref_rt[i, :3, :3]@ref_rt[j, :3, :3].T
            pair_errors.append(float(np.degrees(np.arccos(np.clip((np.trace(a@b.T)-1)/2, -1, 1)))))
    return dict(saved_keyframes=len(names), fit_camera_names=names, scale_predicted_to_reference=s,
                rotation_predicted_to_reference=q.tolist(), translation_predicted_to_reference=t.tolist(),
                ate_rmse_reference_units=float(np.sqrt(np.mean(errors**2))),
                reference_radius_rms=float(np.sqrt(np.mean(np.sum((target-target.mean(0))**2, axis=1)))),
                mean_rotation_error_deg=float(angle.mean()), relative_rotation_mean_deg=float(np.mean(pair_errors)),
                near_collinear=near_collinear, alignment_reliable=not near_collinear,
                predicted_camera_singular_values=spectra[0].tolist(), reference_camera_singular_values=spectra[1].tolist(),
                fit_scope='one global Sim3 from saved training-camera centers; no test camera or RGB fitting',
                camera_errors=[dict(name=n, translation_error_reference_units=float(e), rotation_error_deg=float(a)) for n, e, a in zip(names, errors, angle)],
                missing_input_keyframe_names=sorted(set(scene[variant])-set(names)))


def render(model, rt, k, width, height, verify_alpha=False):
    import torch
    import torch.nn.functional as F
    torch.cuda.set_per_process_memory_fraction(float(__import__('os').environ.get('PART2_CUDA_MEMORY_FRACTION','.30')))
    from diff_gaussian_rasterization import GaussianRasterizationSettings, rasterize_gaussians
    view = torch.as_tensor(rt, dtype=torch.float32, device='cuda').T.contiguous()
    center = -(view[:3, :3]@view[3, :3])
    model.hierarchy.update_cut(center, model.render_tau)
    with model.lock:
        xyz, opacity, dc, rest, logscale, rotation = model._prepare_render_params(False, 1.)
        assert all(torch.isfinite(p).all() for p in [xyz, opacity, dc, rest, logscale, rotation])
        settings = GaussianRasterizationSettings(image_height=height, image_width=width,
             tanfovx=float(width/(2*k[0, 0])), tanfovy=float(height/(2*k[1, 1])),
             bg=torch.zeros(3, device='cuda'), scale_modifier=1.,
             projmatrix=torch.as_tensor(projection(k, width, height), dtype=torch.float32, device='cuda').T.contiguous(),
             sh_degree=model.active_sh_degree, campos=center, prefiltered=False, debug=False)
        empty = torch.empty(0, device='cuda')
        args = (xyz, torch.zeros_like(xyz), dc, rest, empty, torch.sigmoid(opacity),
                torch.exp(logscale), F.normalize(rotation, dim=-1), empty, view)
        rgb, invdepth, _, _ = rasterize_gaussians(*args, settings)
        alpha_rgb, _, _, _ = rasterize_gaussians(*args[:4], torch.ones_like(xyz), *args[5:], settings)
        assert torch.isfinite(rgb).all(), 'Nonfinite raw RGB raster output'
        assert torch.isfinite(invdepth).all(), 'Nonfinite raw inverse-depth raster output'
        assert torch.isfinite(alpha_rgb).all(), 'Nonfinite raw alpha raster output'
        alpha = alpha_rgb.mean(0).clamp(0, 1)
        assert torch.isfinite(alpha).all(), 'Nonfinite compositing alpha'
        check = None
        if verify_alpha:
            white = settings._replace(bg=torch.ones(3, device='cuda'))
            white_rgb, _, _, _ = rasterize_gaussians(*args, white)
            assert torch.isfinite(white_rgb).all(), 'Nonfinite white-background raster output'
            check = float((alpha-(1-(white_rgb-rgb).mean(0))).abs().max())
            assert check < 3e-4, ('Alpha compositing check', check)
    return rgb.clamp(0, 1), invdepth, alpha, check


def check_native(model, metadata):
    import torch
    c = metadata['config']; w, h, f = c['width'], c['height'], c['f']
    rt = np.asarray(metadata['keyframes'][0]['Rt'])
    k = np.array([[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1.]])
    view = torch.as_tensor(rt, dtype=torch.float32, device='cuda').T.contiguous()
    original = model.render(width=w, height=h, view_matrix=view, scaling_modifier=1.)['render'].clamp(0, 1)
    adapted, _, _, check = render(model, rt, k, w, h, verify_alpha=True)
    delta = original-adapted
    rms, maximum = float(delta.square().mean().sqrt()), float(delta.abs().max())
    assert rms < 2e-4, (rms, maximum)
    return dict(native_renderer_equivalence_rms=rms, native_renderer_equivalence_max=maximum,
                alpha_background_identity_max_abs=check)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--scene', required=True)
    p.add_argument('--variant', choices=['full', 'sparse'], required=True)
    p.add_argument('--models', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--vgg-cache', type=Path, required=True)
    p.add_argument('--repo', type=Path)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    config = json.loads(args.config.read_text())
    scene = next(s for s in config['scenes'] if s['name'] == args.scene)
    manifest = Path(scene['manifest'])
    assert sha(manifest) == scene['manifest_sha256']
    source = json.loads(manifest.read_text())
    names = scene[args.variant]
    assert names and len(names) == len(set(names))
    assert not set(names) & set(scene['test'])
    repo = (args.repo or Path(config['repo'])).resolve()
    sys.path.insert(0, str(repo))
    from dataloaders.read_write_model import read_model
    import torch
    import torch.nn.functional as F
    import lpips
    from PIL import Image
    from scene.scene_model import SceneModel
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision('highest')
    cameras, reference, _ = read_model(source['reference_source'])
    ref = {Path(v.name).name: v for v in reference.values()}
    assert set(names+scene['test']) <= set(ref)
    # Check every reconstruction and held-out RGB against the frozen manifest.
    input_hashes = {}
    for name in names+scene['test']:
        path = Path(source['source_images'])/name
        value = sha(path)
        assert value == source['sha256'][name], path
        input_hashes[name] = value
    frozen = []
    for item in config.get('frozen_sources', []):
        value = sha(item['path'])
        assert value == item['sha256'], ('Frozen source changed', item['path'])
        frozen.append(dict(path=item['path'], sha256=value))
    expected_weights = {'vgg16-397923af.pth': '397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0',
                        'vgg.pth': 'a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868'}
    for name, digest in expected_weights.items():
        assert sha(args.vgg_cache/name) == digest, name
    torch.hub.set_dir(str(args.vgg_cache.parent))
    criterion = lpips.LPIPS(net='vgg', version='0.1', model_path=str(args.vgg_cache/'vgg.pth')).eval().cuda()
    offsets = torch.arange(11, dtype=torch.float32, device='cuda')-5
    g = torch.exp(-offsets.square()/(2*1.5**2)); g /= g.sum()
    window = (g[:, None]@g[None, :])[None, None].repeat(3, 1, 1, 1)

    def ssim(x, y):
        ux, uy = F.conv2d(x, window, padding=5, groups=3), F.conv2d(y, window, padding=5, groups=3)
        xx, yy, xy = ux*ux, uy*uy, ux*uy
        vx, vy = F.conv2d(x*x, window, padding=5, groups=3)-xx, F.conv2d(y*y, window, padding=5, groups=3)-yy
        cov = F.conv2d(x*y, window, padding=5, groups=3)-xy
        return float((((2*xy+.01**2)*(2*cov+.03**2))/((xx+yy+.01**2)*(vx+vy+.03**2))).mean())

    models = [x.resolve() for x in args.models]
    assert len(models) == len(set(models)), 'Duplicate model stages'
    before = {str(m): model_hashes(m) for m in models}
    args.output.mkdir(parents=True, exist_ok=False)
    dump(args.output/'protocol.json', dict(scene=args.scene, variant=args.variant, test_names=scene['test'],
         geometry_checks=geometry_checks(), evaluator_sha256=sha(__file__), config_sha256=sha(args.config),
         manifest_sha256=sha(manifest), input_file_sha256=input_hashes, frozen_sources=frozen,
         PSNR='mean per-image -10 log10 RGB MSE in [0,1]',
         SSIM='3DGS Gaussian window11 sigma1.5 padding5; mean all RGB pixels',
         LPIPS='VGG v0.1; explicit 2*x-1; normalize=False; official LPIPS package',
         weights_sha256=expected_weights, dtype='float32; AMP and TF32 disabled',
         image_processing='saved 8-bit RGB PNG at original GT/reference resolution; no crop, resize, mask or color fitting',
         geometry='single training-camera-center Sim3 per stage; exact provided test intrinsics',
         optimization='none; no test image or test-pose optimization',
         opacity_proxy='sum of compositing weights; does not establish geometric completeness or accuracy',
         models_before=before))
    results = []
    with torch.inference_mode(), torch.autocast('cuda', enabled=False):
        for index, path in enumerate(models):
            label = f'{index:02d}_{path.parent.name}_{path.name}'
            dest = args.output/label; renders = dest/'renders'; renders.mkdir(parents=True)
            metadata = json.loads((path/'metadata.json').read_text())
            alignment = align(metadata, scene, args.variant, ref)
            dump(dest/'alignment.json', alignment)
            model = SceneModel.from_scene(str(path), argparse.Namespace())
            native = check_native(model, metadata)
            s = alignment['scale_predicted_to_reference']
            q = np.array(alignment['rotation_predicted_to_reference']); t = np.array(alignment['translation_predicted_to_reference'])
            rows = []; started = time.monotonic()
            print('EVAL_START', str(path), 'keyframes', alignment['saved_keyframes'], flush=True)
            for i, name in enumerate(scene['test']):
                target = ref[name]; rr = image_rt(target); camera = cameras[target.camera_id]
                center_ref = -rr[:3, :3].T@rr[:3, 3]
                center_pred = q.T@(center_ref-t)/s
                rt = np.eye(4); rt[:3, :3] = rr[:3, :3]@q; rt[:3, 3] = -rt[:3, :3]@center_pred
                with Image.open(Path(source['source_images'])/name) as image:
                    rgb = np.asarray(image.convert('RGB')).copy()
                h, w = rgb.shape[:2]
                assert (w, h) == (camera.width, camera.height), (name, rgb.shape, camera)
                pixel_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
                if name in scene.get('pixel_sha256', {}):
                    assert pixel_hash == scene['pixel_sha256'][name]
                rendered, idepth, alpha, _ = render(model, rt, camera_k(camera), w, h)
                pixels = rendered.mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                Image.fromarray(pixels).save(renders/name)
                alpha_np=alpha.detach().cpu().numpy()
                black=(pixels.max(axis=-1)<12)
                gt_not_dark=(rgb.mean(axis=-1)>26)
                (dest/'alpha').mkdir(exist_ok=True)
                Image.fromarray((alpha_np.clip(0,1)*255).round().astype(np.uint8)).save(dest/'alpha'/name)
                pred = torch.as_tensor(pixels.copy(), device='cuda').permute(2, 0, 1)[None].float()/255
                gt = torch.as_tensor(rgb, device='cuda').permute(2, 0, 1)[None].float()/255
                error = (pred-gt).square()
                psnr = float(-10*torch.log10(error.mean().clamp_min(1e-12)))
                distance = float(criterion(pred*2-1, gt*2-1, normalize=False))
                low = alpha <= .95
                row = dict(black_fraction=float(black.mean()), black_uncovered_fraction=float((black & (alpha_np<.1)).mean()), black_opaque_with_bright_gt_fraction=float((black & (alpha_np>.95) & gt_not_dark).mean()), name=name, PSNR=psnr, SSIM=ssim(pred, gt), LPIPS=distance,
                     positive_invdepth_fraction=float((idepth > 0).float().mean()), mean_alpha=float(alpha.mean()),
                     alpha_gt_0_95_fraction=float((alpha > .95).float().mean()), alpha_lt_0_1_fraction=float((alpha < .1).float().mean()),
                     low_alpha_0_95_squared_error_fraction=float(error[0, :, low].sum()/error.sum().clamp_min(1e-20)),
                     width=w, height=h, render_sha256=sha(renders/name), gt_pixel_sha256=pixel_hash)
                assert all(math.isfinite(v) for v in row.values() if isinstance(v, float)), row
                rows.append(row)
                if i == 0 or (i+1) % 10 == 0 or i == len(scene['test'])-1:
                    print('EVAL_PROGRESS', label, i+1, '/', len(scene['test']), flush=True)
                del rendered, idepth, alpha, pred, gt, error
            torch.cuda.synchronize()
            with (dest/'per_image.csv').open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            keys = [k for k, v in rows[0].items() if isinstance(v, float)]
            metrics = {k: float(np.mean([r[k] for r in rows])) for k in keys}
            assert model_hashes(path) == before[str(path)], 'Evaluation changed model files'
            result = dict(model=str(path), scene=args.scene, variant=args.variant, test_frames=len(rows),
                          metrics=metrics, alignment=alignment, renderer_check=native,
                          model_hashes=before[str(path)], models_unchanged=True,
                          evaluation_seconds=time.monotonic()-started)
            dump(dest/'metrics.json', result); results.append(result)
            dump(args.output/'results.json', results)
            print('EVAL_DONE', str(path), json.dumps(metrics), flush=True)
            del model; gc.collect(); torch.cuda.empty_cache()
    after = {str(m): model_hashes(m) for m in models}
    assert before == after
    dump(args.output/'complete.json', dict(status='complete', stages=len(results),
         test_renders=sum(r['test_frames'] for r in results), models_unchanged=True, models_after=after))
    print('EVALUATION_COMPLETE', str(args.output), flush=True)


if __name__ == '__main__':
    main()
