"""Isolated i3dgs threshold ablation and fixed-pose, real-view refinement.

The original repository is imported, not edited. Refinement steps are cumulative
additional Gaussian updates in the same process, retaining its live optimizer.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('-h', '--help', action='help', help='Show launcher options without loading the GPU backend')
    parser.add_argument('--repo', required=True)
    parser.add_argument('--displacement_floor_px', type=float, default=25.0)
    parser.add_argument('--refine_steps', nargs='*', type=int, default=[])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--megaloc_source', required=True)
    parser.add_argument('--working_dir')
    options, remaining = parser.parse_known_args()
    json.dumps(vars(options), allow_nan=False)  # Fail before importing CUDA on invalid audit metadata.
    if not math.isfinite(options.displacement_floor_px) or options.displacement_floor_px < 0:
        parser.error('displacement_floor_px must be finite and nonnegative')
    stages = sorted(set(options.refine_steps))
    if any(step <= 0 for step in stages):
        parser.error('refine_steps must contain positive cumulative additional step counts')
    repo = Path(options.repo).resolve()
    # Native VPR uses a relative cache path. Keep JIT updates in our own workspace.
    os.chdir(Path(options.working_dir).resolve() if options.working_dir else repo)
    sys.path.insert(0, str(repo))
    sys.dont_write_bytecode = True
    os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

    import numpy as np
    import torch
    import huggingface_hub
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('PART2_CUDA_MEMORY_FRACTION','.30')))

    real_hf_download = huggingface_hub.hf_hub_download

    def offline_download(repo_id, filename, *a, **kw):
        if repo_id == 'gberton/MegaLoc':
            path = repo / 'models/MegaLoc' / filename
            if not path.is_file():
                raise FileNotFoundError(path)
            return str(path)
        kw['local_files_only'] = True
        return real_hf_download(repo_id, filename, *a, **kw)

    huggingface_hub.hf_hub_download = offline_download
    real_hub_load = torch.hub.load

    def offline_hub_load(repo_or_dir, model, *a, **kw):
        if repo_or_dir in ('verlab/accelerated_features', 'gmberton/MegaLoc'):
            repo_or_dir = (str(repo / 'submodules/xfeat') if repo_or_dir.startswith('verlab/')
                           else options.megaloc_source)
            kw['source'] = 'local'
            kw.pop('trust_repo', None)
        return real_hub_load(repo_or_dir, model, *a, **kw)

    torch.hub.load = offline_hub_load
    spec = importlib.util.spec_from_file_location('i3dgs_refinement_original_train', repo / 'train.py')
    train = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = train
    spec.loader.exec_module(train)
    sys.argv = [str(repo / 'train.py'), *remaining]
    args = train.get_args()
    if args.viewer_mode != 'none' or args.test_hold != -1 or args.use_colmap_poses or args.eval_poses:
        parser.error('requires viewer_mode=none, test_hold=-1, use_colmap_poses=False, eval_poses=False')
    if args.save_at_finetune_epoch:
        parser.error('use refine_steps; native save_at_finetune_epoch is deliberately disabled')
    output = Path(args.model_path).resolve()
    if output.exists():
        raise FileExistsError(f'New model output directory required: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    audit_path = output.parent / (output.name + '.audit.jsonl')
    summary_path = output.parent / (output.name + '.summary.json')
    if audit_path.exists() or summary_path.exists():
        raise FileExistsError('Audit/summary output already exists; choose a fresh model path')
    summary = {
        'state': 'running', 'seed': options.seed, 'launcher_args': vars(options),
        'original_args': vars(args).copy(), 'source_hashes': {},
        'counts': {phase: {'mapping_calls': 0, 'mapping_requested_iterations': 0,
                          'optimization_step_calls': 0, 'gaussian_optimizer_step_successes': 0}
                   for phase in ('mapping', 'real_only')},
        'bootstrap_attempts': [], 'saved_stages': [],
        'optimizer_resume': 'same-process live optimizer; no serialized optimizer resume claimed',
        'refinement_sampling': 'original finetuning=True training_proba sampler over registered real keyframes',
        'refinement_pose_policy': 'freeze all registered extrinsics; assert exact pose/focal equality',
    }
    for relative in ('train.py', 'args.py', 'scene/scene_model.py', 'scene/scene_model_trainer.py',
                     'scene/keyframe.py', 'scene/hierarchy.py', 'poses/pose_initializer.py', 'scene/vpr_model.py'):
        path = repo / relative
        if path.is_file():
            summary['source_hashes'][relative] = sha256(path)
    summary['source_hashes']['launcher'] = sha256(__file__)
    phase = 'mapping'
    task = None
    bootstrap_context = None
    optimizer_patches = {}
    started = time.time()

    with audit_path.open('x', encoding='utf-8', buffering=1) as audit:
        def event(kind, **data):
            audit.write(json.dumps({'event': kind, 'phase': phase, **data}, allow_nan=False) + '\n')

        def install_optimizer_counter(scene):
            optimizer = scene.gaussian_optimizer
            if optimizer is None:
                raise RuntimeError('Gaussian optimizer missing')
            cls = type(optimizer)
            if cls in optimizer_patches:
                return
            original = cls.step

            def counted_step(opt, *a, **kw):
                result = original(opt, *a, **kw)
                if task is not None and task.scene_model is not None and opt is task.scene_model.gaussian_optimizer:
                    summary['counts'][phase]['gaussian_optimizer_step_successes'] += 1
                return result

            cls.step = counted_step
            optimizer_patches[cls] = original

        original_step = train.SceneModel.optimization_step
        original_loop = train.SceneModel.optimization_loop
        original_match = train.Matcher.__call__

        def counted_optimization_step(scene, *a, **kw):
            if task is not None and scene is task.scene_model:
                summary['counts'][phase]['optimization_step_calls'] += 1
                install_optimizer_counter(scene)
            return original_step(scene, *a, **kw)

        def counted_loop(scene, n_iters):
            if task is not None and scene is task.scene_model:
                counts = summary['counts'][phase]
                counts['mapping_calls'] += 1
                counts['mapping_requested_iterations'] += int(n_iters)
                before = counts['gaussian_optimizer_step_successes']
                event('mapping_start', requested_iterations=int(n_iters), registered_keyframes=len(scene.keyframes))
                result = original_loop(scene, n_iters)
                event('mapping_end', gaussian_steps=counts['gaussian_optimizer_step_successes'] - before)
                return result
            return original_loop(scene, n_iters)

        def audited_match(matcher, *a, **kw):
            result = original_match(matcher, *a, **kw)
            context = bootstrap_context
            if (context is not None and context['candidate_match_expected']
                    and matcher is task.matcher and not context['match_recorded']):
                context['match_recorded'] = True
                dist = torch.norm(result.kpts - result.kpts_other, dim=-1)
                count = len(result.kpts)
                median = float(dist.median().item()) if count else None
                enough = count >= args.min_bootstrap_matches_count
                accepted = not enough or (median is not None and median > task.min_displacement) or context['is_test']
                event('bootstrap_candidate_match', frame_id=context['frame_id'], name=context['name'],
                      previous_name=context['previous_name'], match_count=count,
                      median_displacement_px=median, enough_matches=enough,
                      threshold_px=task.min_displacement, accepted=bool(accepted))
            return result

        train.SceneModel.optimization_step = counted_optimization_step
        train.SceneModel.optimization_loop = counted_loop
        train.Matcher.__call__ = audited_match

        def camera_hash(scene):
            digest = hashlib.sha256()
            for kf in scene.keyframes:
                digest.update(kf.get_Rt().detach().cpu().contiguous().numpy().tobytes())
                digest.update(kf.get_K().detach().cpu().contiguous().numpy().tobytes())
                digest.update(repr((kf.width, kf.height)).encode())
            digest.update(scene.f.detach().cpu().contiguous().numpy().tobytes())
            return digest.hexdigest()

        def live_identity(scene):
            def active_tensor(value):
                # Hierarchy entries are optimizer parameter dictionaries in
                # the original implementation; accept bare tensors as well.
                return value['val'] if isinstance(value, dict) else value

            return {'gaussian_optimizer_id': id(scene.gaussian_optimizer),
                    'active_tensors': {
                        key: {'data_ptr': tensor.data_ptr(), 'shape': list(tensor.shape),
                              'dtype': str(tensor.dtype), 'device': str(tensor.device),
                              'requires_grad': tensor.requires_grad}
                        for key, value in scene.hierarchy.active_gaussians.items()
                        for tensor in [active_tensor(value)]
                        if isinstance(tensor, torch.Tensor)}}

        @torch.no_grad()
        def train_geometry_audit(scene, step):
            """Read live training tracks/cameras; never update BA, poses or tracks."""
            per_keyframe = []
            pooled_errors = []
            totals = {name: 0 for name in ('observations', 'finite_observations',
                                           'positive_z_observations', 'valid_projections')}
            for kf in scene.keyframes:
                record = {'name': kf.info['name'], 'is_test': bool(kf.is_test)}
                if kf.is_test:
                    raise RuntimeError('Test keyframe present in training-only geometry audit')
                try:
                    # Descriptor buffers can be CPU while BA landmarks are CUDA.
                    # Copy returned tensors without moving/mutating the keyframe.
                    mask = kf.desc_kpts.get_has_pt3d().detach().cpu().numpy().reshape(-1).astype(bool)
                    count = int(mask.sum())
                    record['observations'] = count
                    if count == 0:
                        record.update(status='no_observations', finite_observations=0,
                                      positive_z_observations=0, valid_projections=0,
                                      residual_median_px=None, residual_p90_px=None)
                        per_keyframe.append(record)
                        continue
                    xyz = kf.desc_kpts.get_pts3d().detach().cpu().numpy().reshape(-1, 3)[mask].astype(np.float64)
                    uv = kf.desc_kpts.kpts_flat().detach().cpu().numpy().reshape(-1, 2)[mask].astype(np.float64)
                    Rt = kf.get_Rt().detach().cpu().numpy().astype(np.float64)
                    K = kf.get_K().detach().cpu().numpy().astype(np.float64)
                    cam = xyz @ Rt[:3, :3].T + Rt[None, :3, 3]
                    finite = np.isfinite(xyz).all(1) & np.isfinite(uv).all(1) & np.isfinite(cam).all(1)
                    finite &= bool(np.isfinite(K).all() and np.isfinite(Rt).all())
                    positive = finite & (cam[:, 2] > 0)
                    projection_mask = finite & (cam[:, 2] > 1e-8)
                    homogeneous = cam[projection_mask] @ K.T
                    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                        projected = homogeneous[:, :2] / homogeneous[:, 2:3]
                        residual = np.linalg.norm(projected - uv[projection_mask], axis=1)
                    residual = residual[np.isfinite(residual)]
                    record.update(status='ok', finite_observations=int(finite.sum()),
                                  positive_z_observations=int(positive.sum()),
                                  valid_projections=int(residual.size),
                                  residual_median_px=float(np.median(residual)) if residual.size else None,
                                  residual_p90_px=float(np.quantile(residual, 0.9)) if residual.size else None)
                    for name in totals:
                        totals[name] += record[name]
                    pooled_errors.append(residual)
                except Exception as exc:
                    record.update(status='audit_error', error=repr(exc))
                per_keyframe.append(record)
            pooled = np.concatenate(pooled_errors) if pooled_errors else np.empty(0, dtype=np.float64)
            gaussian_finite = {}
            for key in scene.hierarchy.PRIMITIVE_KEYS:
                entry = scene.hierarchy.active_gaussians[key]
                tensor = (entry['val'] if isinstance(entry, dict) else entry).detach()
                finite_count = int(torch.isfinite(tensor).sum().item())
                gaussian_finite[key] = {'elements': tensor.numel(), 'finite_elements': finite_count,
                                        'nonfinite_elements': tensor.numel() - finite_count}
            record = {'additional_steps': step,
                      'semantics': 'live registered real-view BA landmark reprojection; not heldout accuracy',
                      'arithmetic': 'CPU float64 copies; valid projection requires finite input and z > 1e-8',
                      'positive_z_definition': 'finite observation with camera-space z > 0',
                      'status': 'partial' if any(x['status'] == 'audit_error' for x in per_keyframe) else 'ok',
                      **totals,
                      'residual_median_px': float(np.median(pooled)) if pooled.size else None,
                      'residual_p90_px': float(np.quantile(pooled, 0.9)) if pooled.size else None,
                      'per_keyframe': per_keyframe, 'gaussian_finite': gaussian_finite}
            event('train_geometry_audit', **record)
            summary.setdefault('train_geometry_audits', []).append(record)
            return record

        def rng_hash(scene):
            digest = hashlib.sha256()
            digest.update(repr(random.getstate()).encode())
            np_state = np.random.get_state()
            digest.update(np_state[0].encode())
            digest.update(np_state[1].tobytes())
            digest.update(repr(np_state[2:]).encode())
            for state in [torch.get_rng_state(), *torch.cuda.get_rng_state_all(), scene.gs_rng.get_state()]:
                digest.update(state.cpu().contiguous().numpy().tobytes())
            return digest.hexdigest()

        class AuditedTask(train.ReconstructionTask):
            def initialize_modules(self):
                super().initialize_modules()
                self.min_displacement = max(options.displacement_floor_px,
                                            args.min_displacement * math.hypot(self.width, self.height))
                summary['resolution'] = {'width': self.width, 'height': self.height}
                summary['threshold_px'] = self.min_displacement
                event('threshold', **summary['resolution'], threshold_px=self.min_displacement)
                original_bootstrap = self.pose_initializer.initialize_bootstrap

                def audited_bootstrap(desc_kpts, selected_dicts, ordered):
                    entry = {'frame_id': bootstrap_context['frame_id'],
                             'ordered': bool(ordered),
                             'selected_names': [d['info']['name'] for d in selected_dicts]}
                    summary['bootstrap_attempts'].append(entry)
                    event('bootstrap_attempt', **entry)
                    result = original_bootstrap(desc_kpts, selected_dicts, ordered)
                    entry['success'] = result[0] is not None
                    event('bootstrap_result', **entry)
                    return result

                self.pose_initializer.initialize_bootstrap = audited_bootstrap

            def _process_bootstrap_frame(self, image, info, desc_kpts, vpr_feature, frameID, pbar):
                nonlocal bootstrap_context
                candidates = self._recon_bootstrap_keyframe_dicts
                context = {'frame_id': int(frameID), 'name': info['name'],
                           'previous_name': candidates[-1]['info']['name'] if candidates else None,
                           'is_test': bool(info['is_test']), 'match_recorded': False,
                           'candidate_match_expected': bool(candidates and self._recon_ordered_bootstrap)}
                bootstrap_context = context
                event('bootstrap_frame', frame_id=int(frameID), name=info['name'],
                      candidate_count_before=len(candidates), ordered=bool(self._recon_ordered_bootstrap))
                try:
                    return super()._process_bootstrap_frame(image, info, desc_kpts, vpr_feature, frameID, pbar)
                finally:
                    event('bootstrap_frame_end', frame_id=int(frameID), name=info['name'],
                          bootstrap_completed=self._recon_bootstrap_keyframe_dicts is None,
                          candidate_count_after=(None if self._recon_bootstrap_keyframe_dicts is None
                                                 else len(self._recon_bootstrap_keyframe_dicts)))
                    bootstrap_context = None

            def _finalize_reconstruction(self, reconstruction_time):
                nonlocal phase
                if not stages:
                    super()._finalize_reconstruction(reconstruction_time)
                    summary['saved_stages'].append({'additional_steps': 0, 'path': str(output)})
                    return
                scene = self.scene_model
                scene.join_optimization_thread()
                if not scene.keyframes or len(scene.xyz) == 0:
                    raise RuntimeError('No reconstructed real keyframes/Gaussians for refinement')
                if any(kf.is_test for kf in scene.keyframes):
                    raise RuntimeError('Refinement contains test keyframes')
                for kf in scene.keyframes:
                    kf.freeze_pose()
                pose_hash = camera_hash(scene)
                summary['fixed_camera_hash'] = pose_hash

                def save_stage(step):
                    destination = output if step == 0 else output / f'refine_{step:06d}'
                    before = live_identity(scene)
                    rng_before = rng_hash(scene)
                    # Audit happens before serialization, against the live state.
                    geometry = train_geometry_audit(scene, step)
                    previous_mode = scene.inference_mode
                    # Unlike enable_inference_mode(), this does not finalize the
                    # live hierarchy or replace tensors owned by the optimizer.
                    scene.inference_mode = True
                    try:
                        scene.save(str(destination), reconstruction_time, len(self.dataset))
                    finally:
                        scene.inference_mode = previous_mode
                    torch.cuda.synchronize()
                    if camera_hash(scene) != pose_hash:
                        raise RuntimeError('Camera/focal changed while saving fixed-pose stage')
                    if live_identity(scene) != before:
                        raise RuntimeError('Export changed live Gaussian tensors or optimizer identity')
                    if rng_hash(scene) != rng_before:
                        raise RuntimeError('Export unexpectedly consumed experiment random state')
                    if not (destination / 'hierarchy.ply').is_file():
                        raise RuntimeError(f'Gaussian export missing: {destination}')
                    def cpu_state(value):
                        if isinstance(value, torch.Tensor):
                            return value.detach().cpu().clone()
                        if isinstance(value, dict):
                            return {k: cpu_state(v) for k,v in value.items()}
                        if isinstance(value, (list,tuple)):
                            return [cpu_state(v) for v in value]
                        if isinstance(value,(str,int,float,bool,type(None))):
                            return value
                        return {'type':type(value).__name__,'not_serialized':True}
                    optimizer = scene.gaussian_optimizer
                    # Native hierarchy reserves 2M rows, but only the active prefix
                    # participates in Adam updates (step receives N). Do not archive
                    # unused reserve capacity at every small Re10k stage.
                    active_count=scene.hierarchy.active_gaussians_count
                    assert active_count==len(scene.xyz)
                    compact={k:cpu_state(v) for k,v in vars(optimizer).items() if k!='params'}
                    compact['params']={}
                    for key,param in optimizer.params.items():
                        compact['params'][key]={}
                        for name,value in param.items():
                            if isinstance(value,torch.Tensor) and value.ndim and value.shape[0]>=active_count and name in ('val','exp_avg','exp_avg_sq'):
                                value=value[:active_count]
                            compact['params'][key][name]=cpu_state(value)
                    expected=sum(v.numel()*v.element_size() for p in compact['params'].values() for v in p.values() if isinstance(v,torch.Tensor))
                    assert shutil.disk_usage(destination).free>expected+64*1024**2,'Insufficient checkpoint space'
                    payload={'scope':'Native export plus active Gaussian Adam prefix and RNG; unused reserve omitted; CUDA resume not asserted',
                        'additional_steps':step,'camera_hash':pose_hash,
                        'active_gaussian_count':active_count,'reserved_capacity':scene.hierarchy.active_gaussians_capacity,
                        'gaussian_adam':compact,
                        'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
                        'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
                    temporary=destination/'gaussian_adam_state.pth.partial'
                    torch.save(payload,temporary)
                    restored=torch.load(temporary,map_location='cpu',weights_only=False)
                    for key,param in compact['params'].items():
                        for name,value in param.items():
                            if isinstance(value,torch.Tensor):
                                assert torch.equal(value,restored['gaussian_adam']['params'][key][name]),'Adam serialization differs'
                                if value.is_floating_point():assert torch.isfinite(value).all(),'Nonfinite saved Adam prefix'
                    temporary.replace(destination/'gaussian_adam_state.pth')
                    record = {'additional_steps': step, 'path': str(destination),
                              'camera_hash': pose_hash, 'live_optimizer_preserved': True,
                              'rng_unchanged_by_export': True, 'gaussians': len(scene.xyz),
                              'train_geometry_audit_status': geometry['status']}
                    summary['saved_stages'].append(record)
                    event('stage_saved', **record)

                save_stage(0)
                phase = 'real_only'
                scene.inference_mode = False
                initial_count = summary['counts'][phase]['gaussian_optimizer_step_successes']
                for step in range(1, stages[-1] + 1):
                    scene.optimization_step(finetuning=True)
                    if step in stages:
                        torch.cuda.synchronize()
                        actual = summary['counts'][phase]['gaussian_optimizer_step_successes'] - initial_count
                        if actual != step:
                            raise RuntimeError(f'Requested {step} real-only updates but optimizer performed {actual}')
                        if camera_hash(scene) != pose_hash:
                            raise RuntimeError('Fixed camera/focal invariant failed')
                        save_stage(step)
                scene.inference_mode = True

            def _run_finetuning(self, reconstruction_time):
                # All requested refinement has run before hierarchy finalization.
                return

        try:
            random.seed(options.seed)
            np.random.seed(options.seed)
            torch.random.manual_seed(options.seed)
            torch.cuda.manual_seed(options.seed)
            if args.deterministic_poses:
                os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
                torch.use_deterministic_algorithms(True, warn_only=True)
                args.lr_poses = 0.0
                summary['original_args']['lr_poses'] = 0.0
            event('start', source_hashes=summary['source_hashes'], seed=options.seed,
                  launcher_args=vars(options), original_args=summary['original_args'])
            task = AuditedTask(args)
            infos = task.dataset.infos
            if any(info.get('is_test', False) for info in infos.values()):
                raise RuntimeError('Dataset unexpectedly marks input frames as test')
            if any('Rt' in info or 'focal' in info for info in infos.values()):
                raise RuntimeError('Reference camera information unexpectedly loaded')
            summary['input_names'] = [info['name'] for info in infos.values()]
            event('input', names=summary['input_names'], count=len(task.dataset))
            task.run()
            torch.cuda.synchronize()
            if not summary['saved_stages']:
                raise RuntimeError('Reconstruction did not save a stage')
            summary['registered_names'] = [kf.info['name'] for kf in task.scene_model.keyframes]
            summary['gaussians'] = len(task.scene_model.xyz)
            summary['state'] = 'completed'
        except BaseException as exc:
            summary['state'] = 'failed'
            summary['error'] = repr(exc)
            summary['traceback'] = traceback.format_exc()
            raise
        finally:
            summary['elapsed_wall_seconds_nonbenchmark'] = time.time() - started
            event('finish', state=summary['state'], counts=summary['counts'])
            summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
            train.SceneModel.optimization_step = original_step
            train.SceneModel.optimization_loop = original_loop
            train.Matcher.__call__ = original_match
            for cls, original in optimizer_patches.items():
                cls.step = original


if __name__ == '__main__':
    main()
