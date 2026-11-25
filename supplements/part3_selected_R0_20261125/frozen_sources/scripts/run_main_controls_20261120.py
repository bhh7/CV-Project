"""Independent two-round main controls; preserve all historical paired runs.

Reuse only hash-bound initial models, first-round generation caches, and the
already-complete Re10k first rounds / gated trajectory. Each new second-round
generator reads its own branch's first-round checkpoint. No heldout selection.
"""
from pathlib import Path
import argparse
import inspect
import json
import os
import shutil
import run_part3_server_checked_20261119 as g
import run_re10k_paired_20261120 as paired

ROOT = g.ROOT
EXP = ROOT / 'experiments/part3_main_controls_20261120'
HIST = ROOT / 'experiments/part3_i3dgs_geoquery_v1'
RE = ROOT / 'experiments/part3_re10k_paired_20261120'
SCENES = ['Re10k-1', 'Dl3dv-2', 'Waymo-405841']
VARIANTS = ['control', 'gated', 'direct']
g.EXPERIMENT = EXP


def configuration():
    cfg = g.config()
    cfg.update(experiment=EXP.name, scenes=SCENES, seed=0,
        control='Independent cumulative real-only 2000/4000 updates from a shared scene-specific Round0',
        generation='Round1 frozen shared cache; each branch regenerates Round2 from its own Round1 checkpoint',
        sampling='Shared precomputed per-round real-camera choices at every global slot; pseudo replaces every fourth global update',
        branches={'control': '2000 real updates per round',
                  'gated': '1500 real + 500 pseudo, original consistency weights / view acceptance',
                  'direct': '1500 real + 500 pseudo, accept all finite generated views / unit pixel weights'},
        reuse_policy='Exact hash-bound checkpoints and caches; never rewrite historical configuration/checkpoints',
        corrected_re10k='Ten saved estimated keyframes; reuse first round and independent gated second round from paired experiment',
        claims='Matched optimizer update counts and common real slots, not matched real supervision or total compute; one seed',
        topology='Frozen finest leaf set; no densification, camera/exposure optimization or Part2 re-estimation')
    return cfg


def folder(scene, variant):
    return EXP / scene / variant


def stage(rr, variant):
    return ('control' if variant == 'control' else 'generated') + str(rr)


def symlink(source, target):
    source = Path(source).resolve(strict=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.symlink_to(source, target_is_directory=source.is_dir())


def verify_binding():
    binding = g.read(EXP / 'input_binding.json')
    for path, meta in binding['files'].items():
        p = Path(path)
        if p.stat().st_size != meta['bytes'] or g.sha(p) != meta['sha256']:
            raise ValueError('Bound historical input changed: ' + path)
    return binding


def prepare():
    binding = verify_binding()
    if (EXP / 'config.json').exists():
        raise FileExistsError('Experiment already prepared')
    g.write(EXP / 'config.json', configuration())
    imports = {}
    for scene in SCENES:
        base = RE / scene if scene == 'Re10k-1' else HIST / scene
        for variant in VARIANTS:
            dest = folder(scene, variant)
            dest.mkdir(parents=True, exist_ok=False)
            shutil.copy2(base / 'protocol.json', dest / 'protocol.json')
            symlink(base / 'initialization', dest / 'initialization')
            symlink(base / 'sparse_inputs', dest / 'sparse_inputs')
            symlink(base / 'models/initial', dest / 'models/initial')
            symlink(base / 'evaluation/initial', dest / 'evaluation/initial')
            if (base / 'evaluation_cameras.json').exists():
                shutil.copy2(base / 'evaluation_cameras.json', dest / 'evaluation_cameras.json')
            reused = ['models/initial', 'evaluation/initial']
            if variant != 'control':
                genbase = RE / 'round1/gated/Re10k-1' if scene == 'Re10k-1' else base
                symlink(genbase / 'generation/round1', dest / 'generation/round1')
                reused.append('generation/round1')
            if scene == 'Re10k-1':
                origin = RE / 'round1' / variant / scene
                st = stage(1, variant)
                for part in ['models', 'evaluation']:
                    symlink(origin / part / st, dest / part / st)
                    reused.append(part + '/' + st)
                if variant == 'gated':
                    origin = RE / 'round2/gated' / scene
                    for rel in ['models/generated2', 'evaluation/generated2', 'generation/round2']:
                        symlink(origin / rel, dest / rel)
                        reused.append(rel)
            for checkpoint in (dest / 'models').glob('*/checkpoint.pth'):
                original = checkpoint.resolve(strict=True)
                source_exp = RE if original.is_relative_to(RE) else HIST
                imports[str(original)] = {'sha256': g.sha(original),
                    'experiment': str(source_exp), 'config_sha256': g.sha(source_exp / 'config.json')}
            g.write(dest / 'reuse.json', {'scene': scene, 'variant': variant,
                'reused_paths': reused, 'historical_base': str(base),
                'original_bytes_preserved': True, 'test_based_selection': False})
    g.write(EXP / 'checkpoint_imports.json', imports)
    g.write(EXP / 'preparation.json', {'status': 'complete',
        'input_binding_sha256': g.sha(EXP / 'input_binding.json'),
        'bound_files': len(binding['files']), 'independent_round2_trajectories': True,
        'historical_experiments_read_only': True})
    print('PREPARED_MAIN_CONTROLS', len(imports), flush=True)


def install_import_bridge():
    """Load an exact historical checkpoint under its original provenance checks.

    Optimization hyperparameters remain identical. New saves use the new
    experiment config. No checkpoint metadata or optimizer tensor is rewritten.
    """
    original = g.model
    imports = g.read(EXP / 'checkpoint_imports.json')

    def model(folder, cfg, previous=None):
        if previous is None:
            return original(folder, cfg, previous)
        path = Path(previous).resolve(strict=True)
        record = imports.get(str(path))
        if record is None:
            return original(folder, cfg, previous)
        if g.sha(path) != record['sha256']:
            raise ValueError('Imported checkpoint changed')
        source_exp = Path(record['experiment'])
        if g.sha(source_exp / 'config.json') != record['config_sha256']:
            raise ValueError('Historical configuration changed')
        saved = g.EXPERIMENT
        try:
            g.EXPERIMENT = source_exp
            return original(folder, cfg, previous)
        finally:
            g.EXPERIMENT = saved

    g.model = model


def install_direct_generation():
    source = inspect.getsource(g.generation)
    old = "    if not any(o['accepted'] for o in observations):"
    assert source.count(old) == 1
    source = source.replace(old, old[:-1] + " and cfg['_variant'] != 'direct':")
    exec(compile(source, __file__ + '[direct_generation]', 'exec'), g.__dict__)


def train(scene, variant, rr, cfg):
    dest = folder(scene, variant)
    paired.install_paired_train()
    st = stage(rr, variant)
    previous = dest / 'models' / ('initial' if rr == 1 else stage(rr - 1, variant)) / 'checkpoint.pth'
    g.train(dest, {**cfg, '_variant': variant}, st)
    g.write(dest / 'models' / st / 'trajectory.json', {
        'scene': scene, 'variant': variant, 'round': rr,
        'previous_checkpoint_sha256': g.sha(previous),
        'previous_checkpoint_resolved': str(previous.resolve()),
        'own_branch_continuation': True, 'test_used_for_decision': False})


def validate():
    import numpy as np
    import torch
    verify_binding()
    rows = []
    for scene in SCENES:
        mapping = None
        samplers = {}
        for variant in VARIANTS:
            f = folder(scene, variant)
            protocol = g.read(f / 'protocol.json')
            for rr in [0, 1, 2]:
                st = 'initial' if rr == 0 else stage(rr, variant)
                cp = f / 'models' / st / 'checkpoint.pth'
                m = g.read(f / 'evaluation' / st / 'metrics.json')
                assert m['model_sha256'] == g.sha(cp)
                assert m['protocol_sha256'] == g.sha(f / 'protocol.json')
                assert m['count'] == len(protocol['test'])
                assert [x['name'] for x in m['per_image']] == protocol['test']
                if mapping is None:
                    mapping = m['camera_mapping_sha256']
                assert m['camera_mapping_sha256'] == mapping
                for k in ['PSNR', 'SSIM', 'LPIPS']:
                    assert abs(float(np.asarray([x[k] for x in m['per_image']], np.float32).mean()) - m[k]) < 1e-5
                ck = torch.load(cp, map_location='cpu', weights_only=False)
                assert ck['iteration'] == 2000 * rr
                for value in ck['gaussian_capture'][1:10]:
                    assert torch.isfinite(value).all()
                if rr:
                    previous = f / 'models' / ('initial' if rr == 1 else stage(rr - 1, variant)) / 'checkpoint.pth'
                    assert ck['previous_checkpoint_sha256'] == g.sha(previous)
                    assert {int(x['step']) for x in ck['gaussian_capture'][10]['state'].values()} == {2000 * rr}
                    t = g.read(cp.parent / 'training.json')
                    assert t['updates'] == 2000
                    assert t['real_updates'] == (2000 if variant == 'control' else 1500)
                    assert t['pseudo_updates'] == (0 if variant == 'control' else 500)
                    samplers[rr, variant] = g.read(cp.parent / 'sampling.json')
                    if variant != 'control':
                        obs = g.read(f / f'generation/round{rr}/observations.json')
                        assert len(obs) == 4
                        assert all(o['source_checkpoint_sha256'] == g.sha(previous) for o in obs)
                        for o in obs:
                            assert g.sha(f / o['image']) == o['generated_sha256']
                            assert g.sha(f / o['weights']) == o['weights_sha256']
                if variant == 'control' or rr:
                    rows.append({'scene': scene, 'variant': 'initial' if rr == 0 else variant,
                        'round': rr, **{k: m[k] for k in ['PSNR', 'SSIM', 'LPIPS', 'count']},
                        'model_sha256': g.sha(cp), 'reused': cp.parent.is_symlink()})
                del ck
        for rr in [1, 2]:
            c = samplers[rr, 'control']
            real = {u['iteration']: u['view'] for u in c['updates']}
            for variant in ['gated', 'direct']:
                s = samplers[rr, variant]
                assert c['real_schedule'] == s['real_schedule']
                for u in s['updates']:
                    if u['kind'] == 'real':
                        assert real[u['iteration']] == u['view']
        g1 = folder(scene, 'gated') / 'generation/round1/observations.json'
        d1 = folder(scene, 'direct') / 'generation/round1/observations.json'
        assert g.sha(g1) == g.sha(d1)
    g.write(EXP / 'results.json', {'validated': True, 'rows': rows,
        'independent_cumulative_trajectories': True, 'optimizer_updates_per_round': 2000,
        'common_real_update_slots_paired': True, 'real_exposures_matched': False,
        'total_compute_matched': False, 'seeds': [0], 'no_test_selection': True,
        'round1_generated_pool_shared': True, 'round2_generated_from_own_branch': True})
    print(json.dumps(g.read(EXP / 'results.json')), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', required=True, choices=['prepare', 'generate', 'train', 'evaluate', 'validate'])
    ap.add_argument('--scene', default='all', choices=['all'] + SCENES)
    ap.add_argument('--variant', default='initial', choices=['initial'] + VARIANTS)
    ap.add_argument('--round', type=int, default=0)
    ap.add_argument('--phase-id', required=True)
    ap.add_argument('--receipt', required=True, type=Path)
    a = ap.parse_args()
    receipt = g.read(a.receipt)
    assert receipt['phase_id'] == a.phase_id and receipt['snapshot_status'] == 'snapshot_complete'
    assert receipt['crc_verified'] and receipt['snapshot_sha256']
    for rel, h in receipt['source_sha256'].items():
        assert g.sha(ROOT / rel) == h, rel
    state = EXP / 'phases' / a.phase_id
    state.mkdir(parents=True, exist_ok=False)
    g.write(state / 'state.json', {'status': 'running', 'pid': os.getpid(), 'started_utc': g.now(),
        'phase': a.phase, 'scene': a.scene, 'variant': a.variant, 'round': a.round,
        'receipt': receipt})
    try:
        if a.phase == 'prepare':
            prepare()
        elif a.phase == 'validate':
            validate()
        else:
            cfg = g.read(EXP / 'config.json')
            assert cfg == configuration()
            minimum = 24 if a.phase == 'generate' else (8 if a.scene == 'Waymo-405841' else 4)
            g.gpu_guard(minimum, 60)
            g.setup_cuda(cfg['seed'])
            install_import_bridge()
            if a.phase == 'train':
                train(a.scene, a.variant, a.round, cfg)
            elif a.phase == 'generate':
                install_direct_generation()
                g.generation(folder(a.scene, a.variant), {**cfg, '_variant': a.variant}, a.round)
            else:
                g.evaluate(folder(a.scene, a.variant), cfg, stage(a.round, a.variant))
        g.write(state / 'completion.json', {'status': 'complete', 'completed_utc': g.now()})
    except BaseException as e:
        g.write(state / 'completion.json', {'status': 'failed', 'error_type': type(e).__name__,
            'error': str(e), 'completed_utc': g.now()})
        raise


if __name__ == '__main__':
    main()
