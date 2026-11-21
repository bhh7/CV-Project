"""Two-round E1/E3 repetitions from identical frozen Part2 initial models.

Seeds vary Part3 real sampling and diffusion. Part2 poses / Gaussians, camera
splits, hyperparameters and evaluation remain fixed. Heldout diagnostics never
feed view selection, acceptance, thresholds or training.
"""
from pathlib import Path
import argparse
import json
import os
import random
import shutil
import run_main_controls_20261120 as m

g = m.g
ROOT = g.ROOT
EXP = ROOT / 'experiments/part3_seed_repeats_20261120'
BASE = ROOT / 'experiments/part3_main_controls_20261120'
SCENES = ['Re10k-1', 'Waymo-405841']
SEEDS = [1, 2]
VARIANTS = ['control', 'gated']
m.EXP = g.EXPERIMENT = EXP


def configuration():
    cfg = g.config()
    cfg.update(experiment=EXP.name, scenes=SCENES, seed=0, repetition_seeds=SEEDS,
        seed_zero_source=str(BASE),
        seed_policy='Per-trajectory seed overrides config seed at execution; seed0 is a metadata default only',
        initial_policy='Identical Part2 leaf parameters / initial Adam per scene; explicitly reseed Part3 RNG after loading initial checkpoint',
        control='Independent real-only 2000/4000 updates',
        generation='Fresh generation for every seed and round; Round2 regenerated from own gated Round1',
        sampling='Same per-seed per-round real schedule for E1/E3; pseudo replaces every fourth global update',
        branches={'control':'2000 real per round', 'gated':'1500 real + 500 pseudo per round'},
        claims='Part3 random sampling and generation repeats only; Part2 geometry is not independently re-estimated; single indoor and single outdoor scene',
        decisions='No heldout-based method, view, seed or threshold selection; no rollback controller',
        topology='Fixed finest leaf set, cameras, intrinsics, exposure and densification disabled')
    return cfg


def folder(scene, variant, seed):
    return EXP / f'seed{seed}' / scene / variant


def prepare():
    binding = m.verify_binding()
    if (EXP / 'config.json').exists():
        raise FileExistsError('Never overwrite a prepared repetition')
    baseline = g.read(BASE / 'results.json')
    assert baseline['validated'] and baseline['independent_cumulative_trajectories']
    g.write(EXP / 'config.json', configuration())
    imports = {}
    for scene in SCENES:
        source = BASE / scene / 'control'
        cp = (source / 'models/initial/checkpoint.pth').resolve(strict=True)
        origin = m.RE if cp.is_relative_to(m.RE) else m.HIST
        imports[str(cp)] = {'sha256':g.sha(cp), 'experiment':str(origin),
            'config_sha256':g.sha(origin / 'config.json')}
        for seed in SEEDS:
            for variant in VARIANTS:
                dest = folder(scene, variant, seed)
                dest.mkdir(parents=True, exist_ok=False)
                shutil.copy2(source / 'protocol.json', dest / 'protocol.json')
                for rel in ['initialization','sparse_inputs','models/initial','evaluation/initial']:
                    m.symlink(source / rel, dest / rel)
                shutil.copy2(source / 'evaluation_cameras.json', dest / 'evaluation_cameras.json')
                g.write(dest / 'repetition.json', {'scene':scene, 'seed':seed, 'variant':variant,
                    'shared_initial_sha256':g.sha(cp), 'source':str(source),
                    'new_generation_required':variant == 'gated', 'test_selection':False})
    g.write(EXP / 'checkpoint_imports.json', imports)
    g.write(EXP / 'preparation.json', {'status':'complete','bound_files':len(binding['files']),
        'repetitions':4,'trajectories':8,'rounds':2,
        'seed0_results_sha256':g.sha(BASE / 'results.json'),
        'input_binding_sha256':g.sha(EXP / 'input_binding.json')})
    print('PREPARED_SEED_REPEATS', flush=True)


def install_seeded_import():
    m.install_import_bridge()
    original = g.model

    def model(f, cfg, previous=None):
        result = original(f, cfg, previous)
        if previous is not None and result[2] == 0:
            import numpy as np
            import torch
            seed = cfg['seed']
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            print(json.dumps({'event':'part3_rng_reseed_after_initial_restore',
                'seed':seed,'initial_checkpoint_sha256':g.sha(previous)}), flush=True)
        return result

    g.model = model


def diagnostic():
    """Exploratory numeric failure analysis of frozen seed0, with no tuning."""
    import numpy as np
    from PIL import Image
    frozen = {(x['scene'],x['round'],x['variant']):x for x in g.read(BASE / 'results.json')['rows']}
    scenes = []
    for scene in ['Re10k-1','Dl3dv-2','Waymo-405841']:
        rounds = []
        for rr in [1, 2]:
            metrics = {v:g.read(BASE / scene / v / 'evaluation' / m.stage(rr,v) / 'metrics.json')
                       for v in ['control','gated','direct']}
            for v,metric in metrics.items():
                assert metric['model_sha256']==frozen[scene,rr,v]['model_sha256']
            names = [x['name'] for x in metrics['control']['per_image']]
            assert all([x['name'] for x in d['per_image']] == names for d in metrics.values())
            per_image = []
            for i,name in enumerate(names):
                row = {'name':name,'ordinal':i}
                for v in ['gated','direct']:
                    row[v + '_minus_control'] = {k:metrics[v]['per_image'][i][k]-metrics['control']['per_image'][i][k]
                        for k in ['PSNR','SSIM','LPIPS']}
                per_image.append(row)
            comparisons = {}
            for v in ['gated','direct']:
                changes = [x[v + '_minus_control'] for x in per_image]
                comparisons[v] = {k:{'mean_delta':float(np.mean([x[k] for x in changes])),
                    'median_delta':float(np.median([x[k] for x in changes])),
                    'improved_images':sum(x[k] < 0 if k == 'LPIPS' else x[k] > 0 for x in changes),
                    'total_images':len(changes)} for k in ['PSNR','SSIM','LPIPS']}
            observations = []
            f = BASE / scene / 'gated'
            for obs in g.read(f / f'generation/round{rr}/observations.json'):
                assert g.sha(f / obs['image'])==obs['generated_sha256']
                assert g.sha(f / obs['weights'])==obs['weights_sha256']
                sub = (f / obs['image']).parent
                before = np.asarray(Image.open(sub / 'render_before.png').convert('RGB'),dtype=np.float32)/255
                generated = np.asarray(Image.open(f / obs['image']).convert('RGB'),dtype=np.float32)/255
                weights = np.load(f / obs['weights'])
                assert before.shape == generated.shape and weights.shape == before.shape[:2]
                edit = np.abs(before-generated).mean(axis=2)
                supported = weights > 0
                with np.load(sub / 'geometry.npz') as geometry:
                    alpha = geometry['render_alpha']
                    alpha_fraction = float((alpha >= .5).mean())
                observations.append({'id':obs['id'],'accepted':obs['accepted'],
                    'support_fraction':float(supported.mean()),'mean_weight':float(weights.mean()),
                    'mean_rgb_edit':float(edit.mean()),
                    'supported_mean_rgb_edit':float(edit[supported].mean()) if supported.any() else None,
                    'rejected_mean_rgb_edit':float(edit[~supported].mean()) if (~supported).any() else None,
                    'fraction_edit_mass_rejected':float(edit[~supported].sum()/edit.sum()) if edit.sum()>0 else 0.,
                    'alpha_ge_half_fraction':alpha_fraction,'gate':obs['gate']})
            ranked = sorted(per_image, key=lambda x:x['gated_minus_control']['PSNR'])
            rounds.append({'round':rr,'comparisons':comparisons,'per_image':per_image,
                'worst_psnr_cases':ranked[:3],'best_psnr_cases':ranked[-3:],
                'generated_observations':observations})
        scenes.append({'scene':scene,'rounds':rounds})
    packet = {'source_results_sha256':g.sha(BASE / 'results.json'), 'scenes':scenes,
        'purpose':'Exploratory failure diagnosis only; never chooses training thresholds or accepts a branch',
        'limitations':['Frames within a scene are correlated, not independent repeats',
            'Generated targets have no ground-truth RGB; edit magnitude cannot identify hallucinations',
            'Geometry masks and alpha are internal consistency proxies, not geometry truth']}
    g.write(EXP / 'diagnostics_seed0.json', packet)
    for scene in scenes:
        last = scene['rounds'][-1]
        print(json.dumps({'event':'diagnostic','scene':scene['scene'],
            'round2':last['comparisons'],'worst_cases':[x['name'] for x in last['worst_psnr_cases']],
            'pixel_support':[x['support_fraction'] for x in last['generated_observations']]}),flush=True)


def validate():
    import numpy as np
    import torch
    m.verify_binding()
    rows = [x for x in g.read(BASE / 'results.json')['rows']
        if x['scene'] in SCENES and x['variant'] in VARIANTS and x['round'] > 0]
    rows = [{**x,'seed':0} for x in rows]
    schedules = {}
    for scene in SCENES:
        expected_cp = g.sha(BASE / scene / 'control/models/initial/checkpoint.pth')
        expected_mapping = g.sha(BASE / scene / 'control/evaluation_cameras.json')
        for seed in SEEDS:
            for v in VARIANTS:
                f = folder(scene,v,seed)
                protocol = g.read(f / 'protocol.json')
                assert g.sha(f / 'models/initial/checkpoint.pth') == expected_cp
                assert g.sha(f / 'evaluation_cameras.json') == expected_mapping
                for rr in [1,2]:
                    st = m.stage(rr,v)
                    cp = f / 'models' / st / 'checkpoint.pth'
                    prev = f / 'models' / ('initial' if rr == 1 else m.stage(rr-1,v)) / 'checkpoint.pth'
                    metric = g.read(f / 'evaluation' / st / 'metrics.json')
                    assert metric['model_sha256'] == g.sha(cp)
                    assert metric['camera_mapping_sha256'] == expected_mapping
                    assert metric['protocol_sha256'] == g.sha(f / 'protocol.json')
                    assert [x['name'] for x in metric['per_image']] == protocol['test']
                    assert metric['count'] == len(protocol['test'])
                    for k in ['PSNR','SSIM','LPIPS']:
                        assert abs(float(np.asarray([x[k] for x in metric['per_image']],np.float32).mean())-metric[k]) < 1e-5
                    ck = torch.load(cp,map_location='cpu',weights_only=False)
                    assert ck['iteration'] == 2000*rr and ck['previous_checkpoint_sha256'] == g.sha(prev)
                    assert ck['config_sha256'] == g.sha(EXP / 'config.json')
                    assert {int(s['step']) for s in ck['gaussian_capture'][10]['state'].values()} == {2000*rr}
                    for value in ck['gaussian_capture'][1:10]:assert torch.isfinite(value).all()
                    del ck
                    training = g.read(cp.parent / 'training.json')
                    assert training['updates'] == 2000
                    assert training['real_updates'] == (2000 if v=='control' else 1500)
                    assert training['pseudo_updates'] == (0 if v=='control' else 500)
                    sampler = g.read(cp.parent / 'sampling.json')
                    rng = random.Random(seed+10000*rr)
                    expected = [rng.randrange(len(protocol['keyframes'])) for _ in range(2000)]
                    assert sampler['real_schedule'] == expected
                    schedules[scene,seed,rr,v] = sampler
                    if v == 'gated':
                        observations = g.read(f / f'generation/round{rr}/observations.json')
                        assert len(observations)==4 and any(o['accepted'] for o in observations)
                        for o in observations:
                            assert o['source_checkpoint_sha256'] == g.sha(prev)
                            assert o['diffusion']['seed'] == seed+rr
                            assert g.sha(f / o['image']) == o['generated_sha256']
                            assert g.sha(f / o['weights']) == o['weights_sha256']
                    rows.append({'scene':scene,'seed':seed,'variant':v,'round':rr,
                        **{k:metric[k] for k in ['PSNR','SSIM','LPIPS','count']},'model_sha256':g.sha(cp)})
            for rr in [1,2]:
                c = schedules[scene,seed,rr,'control']
                t = schedules[scene,seed,rr,'gated']
                assert c['real_schedule'] == t['real_schedule']
                real = {u['iteration']:u['view'] for u in c['updates']}
                for u in t['updates']:
                    if u['kind']=='real':assert real[u['iteration']]==u['view']
        for rr in [1,2]:
            assert schedules[scene,1,rr,'control']['real_schedule'] != schedules[scene,2,rr,'control']['real_schedule']
    summary = []
    for scene in SCENES:
        for rr in [1,2]:
            by = {(x['seed'],x['variant']):x for x in rows if x['scene']==scene and x['round']==rr}
            stats = {}
            for k in ['PSNR','SSIM','LPIPS']:
                c = np.asarray([by[s,'control'][k] for s in [0,1,2]],dtype=np.float64)
                t = np.asarray([by[s,'gated'][k] for s in [0,1,2]],dtype=np.float64)
                delta = t-c
                stats[k] = {'control_mean':float(c.mean()),'control_sd':float(c.std(ddof=1)),
                    'gated_mean':float(t.mean()),'gated_sd':float(t.std(ddof=1)),
                    'paired_delta_mean':float(delta.mean()),'paired_delta_sd':float(delta.std(ddof=1)),
                    'paired_delta_by_seed':delta.tolist(),
                    'gated_wins':int((delta<0 if k=='LPIPS' else delta>0).sum())}
            summary.append({'scene':scene,'round':rr,'seeds':[0,1,2],'statistics':stats})
    g.write(EXP / 'results.json',{'validated':True,'rows':rows,'summary':summary,
        'new_evaluations':16,'new_test_pairs':480,'independent_two_round_chains':True,
        'unchanged_part2_initialization':True,'common_real_slots_paired':True,
        'real_exposures_matched':False,'total_compute_matched':False,
        'no_test_based_decisions':True,'small_n':3,
        'limitations':['Two scenes only','Three Part3 seeds share fixed Part2 geometry',
                       'Per-frame differences are exploratory and not independent samples']})
    print(json.dumps({'event':'validated_seed_repeats','summary':summary}),flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase',required=True,choices=['prepare','diagnostic','generate','train','evaluate','validate'])
    ap.add_argument('--scene',default='all',choices=['all']+SCENES)
    ap.add_argument('--seed',type=int,default=0,choices=[0,1,2])
    ap.add_argument('--round',type=int,default=0)
    ap.add_argument('--variant',default='initial',choices=['initial']+VARIANTS)
    ap.add_argument('--phase-id',required=True)
    ap.add_argument('--receipt',type=Path,required=True)
    a = ap.parse_args()
    receipt = g.read(a.receipt)
    assert receipt['phase_id']==a.phase_id and receipt['snapshot_status']=='snapshot_complete'
    assert receipt['crc_verified'] and receipt['snapshot_sha256']
    for rel,h in receipt['source_sha256'].items():assert g.sha(ROOT / rel)==h,rel
    state = EXP / 'phases' / a.phase_id
    state.mkdir(parents=True,exist_ok=False)
    g.write(state / 'state.json',{'status':'running','pid':os.getpid(),'started_utc':g.now(),
        'phase':a.phase,'scene':a.scene,'seed':a.seed,'round':a.round,'variant':a.variant,'receipt':receipt})
    try:
        if a.phase=='prepare':prepare()
        elif a.phase=='diagnostic':diagnostic()
        elif a.phase=='validate':validate()
        else:
            cfg = g.read(EXP / 'config.json')
            assert cfg==configuration() and a.seed in SEEDS
            cfg = {**cfg,'seed':a.seed}
            g.gpu_guard(24 if a.phase=='generate' else (8 if a.scene=='Waymo-405841' else 4),60)
            g.setup_cuda(a.seed)
            install_seeded_import()
            f = folder(a.scene,a.variant,a.seed)
            if a.phase=='generate':
                assert a.variant=='gated'
                g.generation(f,cfg,a.round)
            elif a.phase=='train':
                m.paired.install_paired_train()
                g.train(f,{**cfg,'_variant':a.variant},m.stage(a.round,a.variant))
                g.write(f / 'models' / m.stage(a.round,a.variant) / 'repetition_seed.json',
                    {'seed':a.seed,'round':a.round,'variant':a.variant,
                     'initial_rng_reseeded':a.round==1,'part2_initial_unchanged':True})
            else:g.evaluate(f,cfg,m.stage(a.round,a.variant))
        g.write(state / 'completion.json',{'status':'complete','completed_utc':g.now()})
    except BaseException as error:
        g.write(state / 'completion.json',{'status':'failed','error_type':type(error).__name__,
            'error':str(error),'completed_utc':g.now()})
        raise


if __name__=='__main__':main()
