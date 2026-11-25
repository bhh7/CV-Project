"""Fresh RGB-only reconstructions with fixed inputs and predeclared seeds1/2."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiments/part2_quality_multiseed_20261125_v1'
BASE=Path('/var/tmp/qliu608/cv_final/experiments/part2_quality_20261125_v6')
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.partial')
    q.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');q.replace(p)
def run(argv,env):
    print(json.dumps({'command':list(map(str,argv))}),flush=True)
    subprocess.run(list(map(str,argv)),check=True,env=env)
def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','train','evaluate','validate'],required=True)
    p.add_argument('--seed',type=int,choices=[1,2]);p.add_argument('--variant',choices=['uniform','quality'])
    p.add_argument('--receipt',type=Path,required=True);p.add_argument('--phase-id',required=True);a=p.parse_args()
    receipt=read(a.receipt);assert receipt['phase_id']==a.phase_id and receipt['crc_verified'] and receipt['snapshot_status']=='snapshot_complete'
    for rel,h in receipt['source_sha256'].items():assert sha(ROOT/rel)==h,'Receipt source changed: '+rel
    stage=EXP/'phases'/a.phase_id;stage.mkdir(parents=True,exist_ok=False)
    write(stage/'state.json',{'status':'running','phase':a.phase,'seed':a.seed,'variant':a.variant,'backup':receipt})
    spec=read(EXP/'spec.json');native=spec['python'];repo=Path(spec['repo'])
    for name,h in spec['da3_sha256'].items():assert sha(Path(spec['da3_model_dir'])/name)==h
    for name,h in spec['readonly_asset_sha256'].items():assert sha(name)==h
    for row in spec['frozen_backend']:assert sha(row['path'])==row['sha256'],'Native backend changed'
    env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_HOME='/usr/local/cuda-12.4',
        TORCH_HOME='/var/tmp/qliu608/cv_final/cache/torch',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        TMPDIR=str(EXP/'runtime/tmp'),CUPY_CACHE_DIR=str(EXP/'runtime/cupy'),
        PART2_CUDA_MEMORY_FRACTION='.12' if a.phase=='evaluate' else '.20')
    for name in ['TMPDIR','CUPY_CACHE_DIR']:Path(env[name]).mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    try:
        if a.phase=='prepare':
            assert sha(BASE/'inputs/selection.json')==spec['selection_sha256']
            assert sha(BASE/'source_protocol.json')==spec['protocol_sha256']
            selection=read(BASE/'inputs/selection.json');pr=read(BASE/'source_protocol.json')
            assert len(pr['full'])==244 and len(pr['test'])==35
            assert not set(pr['full'])&set(pr['test'])
            # Freeze selection identities; model seeds must not change the chosen images.
            write(EXP/'source_protocol.json',pr);write(EXP/'selection.json',selection)
            for n,h in pr['sha256'].items():assert sha(Path(pr['image_dir'])/n)==h
            write(EXP/'evaluation_manifest.json',{'source_images':pr['image_dir'],'reference_source':pr['reference_dir'],'sha256':pr['sha256']})
            for seed in [1,2]:
                for variant in ['uniform','quality']:
                    names=selection[variant];assert len(set(names))==10 and set(names)<=set(pr['full'])
                    inputs=EXP/f'seed{seed}'/variant/'input/images';inputs.mkdir(parents=True,exist_ok=False)
                    for n in names:(inputs/n).symlink_to((Path(pr['image_dir'])/n).resolve(strict=True))
                write(EXP/f'seed{seed}/input_binding.json',{'seed':seed,'selection_sha256':spec['selection_sha256'],
                    'uniform':selection['uniform'],'quality':selection['quality'],'test':pr['test'],
                    'protocol_sha256':spec['protocol_sha256'],'fresh_RGB_only_reconstruction':True,
                    'no_warm_start_or_reference_poses':True})
            for variant in ['uniform','quality']:
                write(EXP/f'eval_config_{variant}.json',{'repo':str(repo),'frozen_sources':spec['frozen_backend'],
                    'scenes':[{'name':'Re10k-1','manifest':str(EXP/'evaluation_manifest.json'),
                    'manifest_sha256':sha(EXP/'evaluation_manifest.json'),'full':pr['full'],'sparse':selection[variant],'test':pr['test']}]})
            old=BASE/'cupy_cache'
            if old.is_dir():shutil.copytree(old,EXP/'runtime/cupy',dirs_exist_ok=True)
        else:
            assert a.seed in [1,2]
            if a.phase in ['train','evaluate']:
                required=14000 if a.phase=='train' else 8000;stable=0
                write(stage/'state.json',{'status':'waiting_gpu','phase':a.phase,'seed':a.seed,'variant':a.variant})
                while stable<3:
                    free,util=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
                    stable=stable+1 if free>required else 0
                    print(json.dumps({'event':'gpu_wait','free_mib':free,'utilization':util,'stable':stable}),flush=True)
                    if stable<3:time.sleep(10)
                assert shutil.disk_usage(EXP).free>768*1024**2,'Need768MiB before model/evaluation stage'
                write(stage/'state.json',{'status':'executing','phase':a.phase,'seed':a.seed,'variant':a.variant})
            dest=EXP/f'seed{a.seed}';model=dest/str(a.variant)/'model'
            if a.phase=='train':
                assert a.variant in ['uniform','quality']
                run([native,ROOT/'scripts/native_launch_part2_quality.py','--repo',repo,'--working_dir',spec['working_dir'],
                    '--megaloc_source',spec['megaloc_source'],'--displacement_floor_px','0','--refine_steps','300','1000',
                    '--seed',a.seed,'--min_displacement','.005','-s',dest/a.variant/'input','-m',model,
                    '--da3_model_dir',spec['da3_model_dir'],'--viewer_mode','none','--test_hold','-1','--num_iterations','30'],env)
            elif a.phase=='evaluate':
                assert a.variant in ['uniform','quality']
                run([native,ROOT/'scripts/evaluate_part2_quality.py','--repo',repo,'--config',EXP/f'eval_config_{a.variant}.json',
                    '--scene','Re10k-1','--variant','sparse','--models',model,model/'refine_000300',model/'refine_001000',
                    '--output',dest/'evaluation'/a.variant,'--vgg-cache','/var/tmp/qliu608/cv_final/cache/torch/hub/checkpoints'],env)
            else:
                assert a.phase=='validate'
                output=subprocess.check_output([native,str(ROOT/'scripts/check_part2_optimizer_exports.py'),'--experiment',str(dest)],text=True,env=env)
                result=json.loads(output);assert result['status']=='passed' and len(result['records'])==6
                write(dest/'optimizer_export_validation.json',result)
                selection=read(EXP/'selection.json');counts={};registered={}
                for variant in ['uniform','quality']:
                    summary=read(dest/variant/'model.summary.json');assert summary['state']=='completed'
                    assert summary['input_names']==selection[variant]
                    # Partial registration is an experimental outcome, not grounds to hide a seed.
                    assert set(summary['registered_names'])<=set(selection[variant])
                    registered[variant]={'count':len(summary['registered_names']),'names':summary['registered_names'],
                        'missing':sorted(set(selection[variant])-set(summary['registered_names']))}
                    assert summary['counts']['real_only']['gaussian_optimizer_step_successes']==1000
                    counts[variant]=summary['counts']
                write(dest/'matched_training_validation.json',{'status':'passed','counts':counts,'registration':registered,
                    'mapping_budget_matched':counts['uniform']['mapping']['gaussian_optimizer_step_successes']==counts['quality']['mapping']['gaussian_optimizer_step_successes']})
        write(stage/'completion.json',{'status':'complete','seconds_including_wait':time.monotonic()-started})
    except BaseException as e:
        write(stage/'completion.json',{'status':'failed','type':type(e).__name__,'error':str(e)});raise
if __name__=='__main__':main()
