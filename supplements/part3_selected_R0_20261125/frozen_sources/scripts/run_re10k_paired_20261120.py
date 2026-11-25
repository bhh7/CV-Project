"""Corrected 10-keyframe Re10k: two paired rounds and direct-fusion ablation.

Each phase requires a verified local source snapshot receipt. Test RGBs/poses
are opened only by evaluate(); model selection never uses heldout metrics.
"""
from pathlib import Path
import argparse, hashlib, inspect, json, os, random, shutil, subprocess, sys
import run_part3_server_checked_20261119 as g

ROOT=g.ROOT
EXP=ROOT/'experiments/part3_re10k_paired_20261120'
HISTORICAL=ROOT/'experiments/part3_i3dgs_geoquery_v1'
SOURCE=Path('/data/disk2/home/rliu595/aiaa3201/experiments/part2_refinement_20261119/Re10k_sparse_v1/floor0/model')
g.EXPERIMENT=EXP


def configuration():
    cfg=g.config()
    cfg.update(experiment=EXP.name,scenes=['Re10k-1'],seed=0,
       route='Corrected Part2 sparse 10-keyframe floor0 leaf export; no added Part2 refinement',
       control='Each round C/G/D starts from identical checkpoint, optimizer and RNG; round2 common source is gated round1, predeclared independently of test metrics',
       branches={'control':'2000 real-only updates',
                 'gated':'1500 real + 500 pseudo updates; archived consistency weights and view acceptance',
                 'direct':'same generated RGB/cameras; accept every generated view, unit pixel weights; 1500 real + 500 pseudo updates'},
       sampling='Per-round precomputed 2000 real-camera choices for every global slot, shared by all branches; pseudo global iteration modulo4',
       generation='4 fixed baseline-ranked interpolated targets per round; round2 regenerates from gated round1; full generated history retained',
       claims='Single scene and seed; matched optimizer updates, not matched number of real-image exposures; direct versus gated tests combined view/pixel gate',
       max_gaussians_policy='densification disabled; max_gaussians does not cap imported leaf count',
       part2_status='Corrected source bound by source_binding.json, ten saved keyframes; old five-keyframe experiment remains unchanged')
    return cfg


def base_scene():return EXP/'Re10k-1'


def scene_folder(round_index,variant):
    return EXP/f'round{round_index}'/variant/'Re10k-1'


def stage(round_index,variant):
    return ('control' if variant=='control' else 'generated')+str(round_index)


def previous_folder(round_index):
    return base_scene()/'models/initial' if round_index==1 else scene_folder(1,'gated')/'models/generated1'


def prepare():
    import numpy as np
    from part3.i3dgs_import import parse_i3dgs_training_cameras
    if (EXP/'config.json').exists():raise FileExistsError('Experiment already prepared')
    binding=g.read(EXP/'source_binding.json')
    for row in binding['files']:
        if g.sha(SOURCE/row['path'])!=row['sha256']:raise ValueError('Corrected Part2 source changed')
    cfg=configuration();g.write(EXP/'config.json',cfg)
    source_dir=EXP/'source_models/Re10k-1/model';source_dir.mkdir(parents=True)
    records=[]
    for row in binding['files']:
        target=source_dir/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(SOURCE/row['path'],target)
        assert g.sha(target)==row['sha256']
        records.append({'scene':'Re10k-1','path':str(target.relative_to(EXP/'source_models')),
                        'sha256':row['sha256'],'bytes':target.stat().st_size})
    g.write(EXP/'source_models/source_manifest.json',records)
    old=HISTORICAL/'Re10k-1/protocol.json';protocol=g.read(old)
    if g.sha(old)!=binding['historical_protocol_sha256']:raise ValueError('Historical dataset protocol changed')
    cameras=parse_i3dgs_training_cameras(source_dir/'metadata.json')
    names=[c['name'] for c in cameras]
    assert names==protocol['sparse'] and len(names)==10
    assert not set(names)&set(protocol['test'])
    assert not {protocol['sha256'][n] for n in names}&{protocol['sha256'][n] for n in protocol['test']}
    folder=base_scene();folder.mkdir()
    protocol.update(keyframes=names,part2_model_metadata_sha256=g.sha(source_dir/'metadata.json'),
        config_sha256=g.sha(EXP/'config.json'),frozen_utc=g.now(),
        corrected_source_binding_sha256=g.sha(EXP/'source_binding.json'),
        historical_protocol_sha256=g.sha(old),
        split_policy='Same original all-list stride30 offset1 sparse10 and holdout8 test35; all ten estimated keyframe poses now saved')
    protocol['counts']['saved_keyframes']=10
    image_dir=folder/'sparse_inputs/images';image_dir.mkdir(parents=True)
    # Byte verification is dataset integrity, never optimization/selection.
    for name in protocol['sparse']+protocol['test']:
        assert g.sha(Path(protocol['image_dir'])/name)==protocol['sha256'][name]
    for name in names:(image_dir/name).symlink_to((Path(protocol['image_dir'])/name).resolve(strict=True))
    g.write(folder/'protocol.json',protocol)
    g.write(EXP/'preparation.json',{'sparse_input_count':10,'saved_estimated_cameras':10,'heldout_count':35,
        'corrected_source':str(SOURCE),'source_binding_sha256':g.sha(EXP/'source_binding.json'),
        'Part2_extra_refinement_used':False,'heldout_used_for_selection':False})


def materialize(round_index,variant):
    dest=scene_folder(round_index,variant)
    if dest.exists():return dest
    dest.mkdir(parents=True)
    source=base_scene()
    shutil.copy2(source/'protocol.json',dest/'protocol.json')
    shutil.copytree(source/'initialization',dest/'initialization')
    images=dest/'sparse_inputs/images';images.mkdir(parents=True)
    for name in g.read(source/'protocol.json')['sparse']:
        (images/name).symlink_to((source/'sparse_inputs/images'/name).resolve(strict=True))
    predecessor='initial' if round_index==1 else ('control1' if variant=='control' else 'generated1')
    shutil.copytree(previous_folder(round_index),dest/'models'/predecessor)
    assert g.sha(dest/'models'/predecessor/'checkpoint.pth')==g.sha(previous_folder(round_index)/'checkpoint.pth')
    if round_index==2 and variant!='control':
        shutil.copytree(scene_folder(1,'gated')/'generation/round1',dest/'generation/round1')
    return dest


def install_paired_train():
    """Reuse the checked production loop with explicit branch/sampler changes."""
    source=inspect.getsource(g.train)
    def change(old,new):
        nonlocal source
        assert source.count(old)==1,old
        source=source.replace(old,new)
    change("            if not any(item['accepted'] for item in observations):",
           "            if cfg['_variant'] != 'direct' and not any(item['accepted'] for item in observations):")
    change("                if item['accepted']:","                if item['accepted'] or cfg['_variant']=='direct':")
    change("                    require_finite(weights, 'pseudo weights')",
           "                    if cfg['_variant']=='direct':\n                        weights=torch.ones_like(weights)\n                    require_finite(weights, 'pseudo weights')")
    change('    real_updates = pseudo_updates = 0',
           "    real_updates = pseudo_updates = 0\n    schedule_rng=random.Random(cfg['seed']+10000*int(stage[-1]))\n    real_schedule=[schedule_rng.randrange(len(cameras)) for _ in range(end-start)]\n    training_views=[]")
    change('            c=random.choice(cameras)','            c=cameras[real_schedule[iteration-start-1]]')
    change("        pkg=render(c,gaussians,pipe(),bg,separate_sh=False,use_trained_exp=False)",
           "        training_views.append({'iteration':iteration,'kind':'pseudo' if use_pseudo else 'real','view':c.image_name})\n        pkg=render(c,gaussians,pipe(),bg,separate_sh=False,use_trained_exp=False)")
    change("    write(dest/'training.json',", "    write(dest/'sampling.json',{'variant':cfg['_variant'],'real_schedule':real_schedule,'updates':training_views})\n    write(dest/'training.json',")
    change("'sampling_policy':'global_iteration_mod4; historical v1'",
           "'sampling_policy':'precomputed per-round real schedule; pseudo global_iteration_mod4','variant':cfg['_variant'],'sampling_sha256':sha(dest/'sampling.json')")
    exec(compile(source,__file__+'[paired_train]','exec'),g.__dict__)


def train(round_index,variant,cfg):
    folder=materialize(round_index,variant)
    if variant=='direct':
        origin=scene_folder(round_index,'gated')/f'generation/round{round_index}'
        shutil.copytree(origin,folder/f'generation/round{round_index}')
    install_paired_train()
    g.train(folder,{**cfg,'_variant':variant},stage(round_index,variant))
    current=folder/'models'/stage(round_index,variant)
    g.write(current/'pairing.json',{'round':round_index,'variant':variant,
        'common_start_checkpoint_sha256':g.sha(previous_folder(round_index)/'checkpoint.pth'),
        'common_start_policy':'initial' if round_index==1 else 'gated_round1_fixed_before_test_metrics',
        'config_sha256':g.sha(EXP/'config.json'),
        'direct_images_shared_with_gated':variant=='direct',
        'test_RGB_or_pose_read':False})


def evaluate(round_index,variant,cfg):
    folder=base_scene() if round_index==0 else scene_folder(round_index,variant)
    g.evaluate(folder,cfg,'initial' if round_index==0 else stage(round_index,variant))


def validate():
    import numpy as np
    import torch
    rows=[];comparisons=[]
    mapping_hash=None
    for rr in [0,1,2]:
        samplers={};metrics={}
        for variant in (['initial'] if rr==0 else ['control','gated','direct']):
            folder=base_scene() if rr==0 else scene_folder(rr,variant)
            st='initial' if rr==0 else stage(rr,variant)
            p=folder/'models'/st/'checkpoint.pth'
            m=g.read(folder/'evaluation'/st/'metrics.json')
            assert m['count']==35 and m['model_sha256']==g.sha(p)
            if mapping_hash is None:mapping_hash=m['camera_mapping_sha256']
            assert m['camera_mapping_sha256']==mapping_hash
            assert [x['name'] for x in m['per_image']]==g.read(folder/'protocol.json')['test']
            for k in ['PSNR','SSIM','LPIPS']:
                assert abs(float(np.asarray([x[k] for x in m['per_image']],np.float32).mean())-m[k])<1e-5
            row={'round':rr,'variant':variant,**{k:m[k] for k in ['PSNR','SSIM','LPIPS','count']}}
            ck=torch.load(p,map_location='cpu',weights_only=False)
            assert all(torch.isfinite(x).all() for x in ck['gaussian_capture'][1:10])
            if rr:
                assert ck['previous_checkpoint_sha256']==g.sha(previous_folder(rr)/'checkpoint.pth')
                assert ck['iteration']==2000*rr
                assert {int(x['step']) for x in ck['gaussian_capture'][10]['state'].values()}=={2000*rr}
                t=g.read(p.parent/'training.json');s=g.read(p.parent/'sampling.json')
                assert t['updates']==2000 and t['real_updates']==(2000 if variant=='control' else 1500)
                assert t['pseudo_updates']==(0 if variant=='control' else 500)
                samplers[variant]=s
                row.update(real_updates=t['real_updates'],pseudo_updates=t['pseudo_updates'])
                metrics[variant]=m
            rows.append(row)
        if rr:
            assert samplers['control']['real_schedule']==samplers['gated']['real_schedule']==samplers['direct']['real_schedule']
            # Rejected views are deliberately retained only by direct fusion.
            # Common real slots must still match even when pseudo pools differ.
            pseudo_schedule_identical=samplers['gated']['updates']==samplers['direct']['updates']
            real={x['iteration']:x['view'] for x in samplers['control']['updates']}
            for u in samplers['gated']['updates']:
                if u['kind']=='real':assert real[u['iteration']]==u['view']
            for generation_round in range(1,rr+1):
                gated=scene_folder(rr,'gated');direct=scene_folder(rr,'direct')
                obs=g.read(gated/f'generation/round{generation_round}/observations.json')
                assert len(obs)==4
                assert g.sha(gated/f'generation/round{generation_round}/observations.json')==g.sha(direct/f'generation/round{generation_round}/observations.json')
                source_hash=g.sha(previous_folder(generation_round)/'checkpoint.pth')
                for o in obs:
                    assert o['source_checkpoint_sha256']==source_hash
                    assert g.sha(gated/o['image'])==g.sha(direct/o['image'])==o['generated_sha256']
                    assert g.sha(gated/o['weights'])==g.sha(direct/o['weights'])==o['weights_sha256']
            for left,right in [('gated','control'),('direct','control'),('gated','direct')]:
                comparisons.append({'round':rr,'comparison':left+'_minus_'+right,
                    'gated_direct_view_schedule_identical':pseudo_schedule_identical,
                    **{k:metrics[left][k]-metrics[right][k] for k in ['PSNR','SSIM','LPIPS']}})
    g.write(EXP/'results.json',{'validated':True,'rows':rows,'comparisons':comparisons,
        'all_seven_evaluations_share_camera_mapping_sha256':mapping_hash,
        'real_exposures_matched':False,'optimizer_updates_matched':True,
        'round2_starts_from_gated_round1_for_all_three':True,
        'limitations':['One scene and seed','Paired round2 control is not an independent cumulative real-only trajectory',
                       'Gate ablation removes both view rejection and pixel weighting; cannot separate their contributions',
                       'Direct and gated share image pool; if acceptance differs, view schedules can differ and must be reported']})
    print(json.dumps(g.read(EXP/'results.json')),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',required=True,choices=['prepare','initialize','generate','train','evaluate','validate'])
    ap.add_argument('--round',type=int,default=0);ap.add_argument('--variant',default='initial',choices=['initial','control','gated','direct'])
    ap.add_argument('--receipt',type=Path,required=True);ap.add_argument('--phase-id',required=True)
    a=ap.parse_args();receipt=g.read(a.receipt)
    assert receipt['phase_id']==a.phase_id and receipt['snapshot_status']=='snapshot_complete' and receipt['crc_verified'] and receipt['snapshot_sha256']
    for rel,h in receipt['source_sha256'].items():assert g.sha(ROOT/rel)==h,rel
    state=EXP/'phases'/a.phase_id;state.mkdir(parents=True,exist_ok=False)
    g.write(state/'state.json',{'status':'running','pid':os.getpid(),'started_utc':g.now(),'receipt':receipt,
        'phase':a.phase,'round':a.round,'variant':a.variant})
    try:
        if a.phase=='prepare':prepare()
        elif a.phase=='validate':validate()
        else:
            cfg=g.read(EXP/'config.json');assert cfg==configuration()
            g.gpu_guard(24 if a.phase=='generate' else 4,60)
            g.setup_cuda(cfg['seed'])
            if a.phase=='initialize':g.initialize(base_scene(),cfg)
            elif a.phase=='generate':g.generation(materialize(a.round,'gated'),cfg,a.round)
            elif a.phase=='train':train(a.round,a.variant,cfg)
            else:evaluate(a.round,a.variant,cfg)
        g.write(state/'completion.json',{'status':'complete','completed_utc':g.now()})
    except BaseException as e:
        g.write(state/'completion.json',{'status':'failed','error_type':type(e).__name__,'error':str(e),'completed_utc':g.now()})
        raise


if __name__=='__main__':main()
