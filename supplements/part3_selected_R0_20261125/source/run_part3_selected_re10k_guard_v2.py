"""New Re10k Part3 cohort; predeclared selected seed0 R0, independent matched branches."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiments/part3_selected_re10k_20261125_v1'
SCENE='Re10k-1';VARIANTS=['control','gated','direct']
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial')
    t.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');t.replace(p)
def base():return EXP/'base'/SCENE
def branch(v):return EXP/SCENE/v
def link(src,dst):
    src=Path(src).resolve(strict=True);dst.parent.mkdir(parents=True,exist_ok=True)
    assert not dst.exists() and not dst.is_symlink();dst.symlink_to(src,target_is_directory=src.is_dir())
def configuration(g,spec):
    cfg=g.config();cfg.update(experiment=EXP.name,scenes=[SCENE],seed=0,rounds=2,
        route='Quality-selected Part2 seed0 mapping R0; fresh standard3DGS Adam shared by all Part3 branches',
        part2_status='Predeclared selected seed0 before multiseed evaluation; no best-seed or test-based R0 selection',
        source_model=str(spec['source_model']),source_binding_sha256=sha(EXP/'input_binding.json'),
        source_mapping_steps=90,source_additional_refinement_steps=0,
        optimizer_policy='Part2 active native Adam is archived but not converted between optimizers; fresh standard3DGS Adam for every branch',
        control='Independent real-only2000/4000 cumulative updates from shared R0',
        branches={'control':'2000 real/round','gated':'1500 real +500 consistency-weighted pseudo/round',
                  'direct':'1500 real +500 unit-weight pseudo/round'},
        sampling='Same precomputed real-camera schedule at common global slots; matched updates, not real exposures or total compute',
        generation='Round1 gated/direct share identical generated pool; each Round2 uses its own branch Round1 model',
        topology='Frozen native finest leaves, estimated cameras, intrinsics and exposure; no densification',
        cohort_boundary='Separate new R0/cohort; old Part3 results are not overwritten or mixed numerically')
    return cfg
def prepare(g,spec):
    from part3.i3dgs_import import export_i3dgs_leaves,parse_i3dgs_training_cameras
    assert not (EXP/'config.json').exists(),'Prepared cohort is immutable'
    binding=read(EXP/'input_binding.json')
    for path,meta in binding['files'].items():assert Path(path).stat().st_size==meta['bytes'] and sha(path)==meta['sha256']
    cfg=configuration(g,spec);write(EXP/'config.json',cfg)
    source=Path(spec['source_model']);staged=EXP/'source_models'/SCENE/'model';staged.mkdir(parents=True,exist_ok=False)
    records=[]
    for e in spec['source_files']:
        target=staged/e['path'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/e['path'],target)
        assert sha(target)==e['sha256'];records.append({'scene':SCENE,'path':str(target.relative_to(EXP/'source_models')),'sha256':e['sha256'],'bytes':e['bytes']})
    write(EXP/'source_models/source_manifest.json',records)
    pr=read(spec['source_protocol']);selection=read(spec['source_selection']);names=selection['quality']
    cameras=parse_i3dgs_training_cameras(staged/'metadata.json');assert [c['name'] for c in cameras]==names and len(names)==10
    assert set(names)<=set(pr['full']) and not set(names)&set(pr['test']) and len(pr['test'])==35
    assert not {pr['pixel_sha256'][n] for n in names}&{pr['pixel_sha256'][n] for n in pr['test']}
    for key in ['corrected_source_binding_sha256','historical_protocol_sha256','part2_source_manifest_sha256']:
        pr.pop(key,None)
    pr.update(sparse=names,keyframes=names,config_sha256=sha(EXP/'config.json'),frozen_utc=g.now(),
        part2_model_metadata_sha256=sha(staged/'metadata.json'),new_source_binding_sha256=sha(EXP/'input_binding.json'),
        split_policy='Same244/35 source split; frozen quality-selected10 input identities, no new camera estimation')
    pr['counts'].update(sparse=10,saved_keyframes=10)
    for folder in [base(),*[branch(v) for v in VARIANTS]]:
        folder.mkdir(parents=True,exist_ok=False);write(folder/'protocol.json',pr)
        images=folder/'sparse_inputs/images';images.mkdir(parents=True)
        for name in names:
            p=Path(pr['image_dir'])/name;assert sha(p)==pr['sha256'][name];(images/name).symlink_to(p.resolve(strict=True))
    pre=EXP/'preflight';pre.mkdir()
    conversion=export_i3dgs_leaves(staged/'hierarchy.ply',pre/'imported_leaves.ply',pre/'conversion.json')
    for rel,h in spec['frozen_dependencies'].items():
        target=EXP/'frozen_sources'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,target);assert sha(target)==h
    write(EXP/'preparation.json',{'status':'complete','saved_cameras':10,'test_frames':35,'source_seed':0,
        'source_stage':'mapping','source_choice_predeclared':True,'test_used_to_select_R0':False,
        'conversion':conversion,'new_reference_poses_estimated':False,'fresh_part3_Adam_explicit':True})
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',required=True,choices=['prepare','initialize','generate','train','evaluate','validate'])
    ap.add_argument('--variant',choices=['initial',*VARIANTS],default='initial');ap.add_argument('--round',type=int,choices=[0,1,2],default=0)
    ap.add_argument('--phase-id',required=True);ap.add_argument('--receipt',type=Path,required=True);a=ap.parse_args()
    receipt=read(a.receipt);assert receipt['phase_id']==a.phase_id and receipt['crc_verified'] and receipt['snapshot_status']=='snapshot_complete'
    for rel,h in receipt['source_sha256'].items():assert sha(ROOT/rel)==h
    spec=read(EXP/'spec.json')
    for rel,h in spec['frozen_dependencies'].items():assert sha(ROOT/rel)==h,'Frozen Part3 dependency changed: '+rel
    for path,meta in read(EXP/'input_binding.json')['files'].items():assert sha(path)==meta['sha256'],'R0 input changed'
    state=EXP/'phases'/a.phase_id;state.mkdir(parents=True,exist_ok=False)
    write(state/'state.json',{'status':'running','phase':a.phase,'variant':a.variant,'round':a.round,'backup':receipt})
    import run_main_controls_20261120 as m
    g=m.g;m.EXP=g.EXPERIMENT=EXP;m.SCENES=[SCENE];m.VARIANTS=VARIANTS
    started=time.monotonic()
    try:
        if a.phase=='prepare':prepare(g,spec)
        else:
            cfg=read(EXP/'config.json');assert cfg==configuration(g,spec)
            if a.phase=='validate':
                m.validate();result=read(EXP/'results.json');result.update(new_selected_R0=True,
                    source_seed_predeclared=0,native_Part2_vs_flat_Part3_metrics_not_interchangeable=True,
                    source_model_binding_sha256=sha(EXP/'input_binding.json'))
                write(EXP/'results.json',result)
            else:
                cpu_only=a.phase=='generate' and a.variant=='direct' and a.round==1
                # R1 pool copying needs no GPU; other generation keeps18.4GiB allocator cap plus4GiB free headroom.
                required=0 if cpu_only else (22528 if a.phase=='generate' else 8192);stable=0
                write(state/'state.json',{'status':'waiting_gpu','phase':a.phase,'variant':a.variant,'round':a.round})
                while stable<3 and not cpu_only:
                    free,util=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
                    stable=stable+1 if free>=required else 0
                    print(json.dumps({'event':'gpu_wait','free_mib':free,'utilization':util,'stable':stable}),flush=True)
                    if stable<3:time.sleep(10)
                assert shutil.disk_usage(EXP).free>768*1024**2
                if not cpu_only:
                    g.setup_cuda(cfg['seed'])
                    import torch
                    torch.cuda.set_per_process_memory_fraction(.38 if a.phase=='generate' else .14)
                write(state/'state.json',{'status':'executing','phase':a.phase,'variant':a.variant,'round':a.round})
                if a.phase=='initialize':
                    g.initialize(base(),cfg)
                    for v in VARIANTS:
                        link(base()/'initialization',branch(v)/'initialization');link(base()/'models/initial',branch(v)/'models/initial')
                elif a.phase=='generate':
                    assert a.variant in ['gated','direct'] and a.round in [1,2]
                    if a.round==1 and a.variant=='direct':
                        source=branch('gated')/'generation/round1';dest=branch('direct')/'generation/round1';dest.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copytree(source,dest);assert sha(source/'observations.json')==sha(dest/'observations.json')
                    else:
                        if a.variant=='direct':m.install_direct_generation()
                        g.generation(branch(a.variant),{**cfg,'_variant':a.variant},a.round)
                elif a.phase=='train':
                    assert a.variant in VARIANTS and a.round in [1,2];m.train(SCENE,a.variant,a.round,cfg)
                else:
                    assert a.phase=='evaluate'
                    if a.variant=='initial':
                        g.evaluate(base(),cfg,'initial')
                        for v in VARIANTS:
                            shutil.copy2(base()/'evaluation_cameras.json',branch(v)/'evaluation_cameras.json')
                            link(base()/'evaluation/initial',branch(v)/'evaluation/initial')
                    else:g.evaluate(branch(a.variant),cfg,m.stage(a.round,a.variant))
        write(state/'completion.json',{'status':'complete','seconds_including_wait':time.monotonic()-started})
    except BaseException as e:
        write(state/'completion.json',{'status':'failed','type':type(e).__name__,'error':str(e)});raise
if __name__=='__main__':main()
