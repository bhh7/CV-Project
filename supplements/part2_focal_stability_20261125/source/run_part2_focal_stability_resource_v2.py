"""Two predeclared training-only focal policies; fresh uniform10 RGB reconstructions."""
import argparse,hashlib,json,math,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiments/part2_focal_stability_20261125_v1'
BASE=ROOT/'experiments/part2_quality_multiseed_20261125_v1'
POLICIES=['init_only','locked']
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.partial');q.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');q.replace(p)
def run(argv,env):
    argv=list(map(str,argv));print(json.dumps({'command':argv}),flush=True)
    if not any(x.endswith('/native_launch_part2_quality.py') for x in argv):
        subprocess.run(argv,env=env,check=True);return
    child=subprocess.Popen(argv,env=env);samples=[];began=time.monotonic()
    while child.poll() is None:
        try:
            report=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=10)
        except (OSError,subprocess.SubprocessError):
            report=''  # Telemetry loss must not detach or stop the native training child.
        for line in report.splitlines():
            values=[x.strip() for x in line.split(',')]
            if len(values)==2 and values[0]==str(child.pid) and values[1].isdigit():
                samples.append({'seconds':time.monotonic()-began,'used_mib':int(values[1])})
        time.sleep(3)
    output=Path(argv[argv.index('-m')+1])
    write(output.parent/'gpu_memory_samples.json',{'pid':child.pid,'allocator_fraction':.18,
        'minimum_free_mib':13000,'samples':samples,'peak_nvidia_mib':max((x['used_mib'] for x in samples),default=None),
        'returncode':child.returncode,'scope':'Own native process only, three-second sampling; may miss short peaks'})
    if child.returncode:raise subprocess.CalledProcessError(child.returncode,argv)

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','prior','train','evaluate','validate'],required=True)
    p.add_argument('--seed',type=int,choices=[0,1,2]);p.add_argument('--policy',choices=POLICIES)
    p.add_argument('--receipt',type=Path,required=True);p.add_argument('--phase-id',required=True);a=p.parse_args()
    receipt=read(a.receipt);assert receipt['phase_id']==a.phase_id and receipt['crc_verified'] and receipt['snapshot_status']=='snapshot_complete'
    for rel,h in receipt['source_sha256'].items():assert sha(ROOT/rel)==h,'Receipt source changed: '+rel
    spec=read(EXP/'spec.json')
    for name,h in spec['da3_sha256'].items():assert sha(Path(spec['da3_model_dir'])/name)==h
    for name,h in spec['readonly_asset_sha256'].items():assert sha(name)==h
    for row in spec['frozen_backend']:assert sha(row['path'])==row['sha256'],'Native backend changed'
    for name,h in spec['focal_dependency_sha256'].items():assert sha(name)==h,'Focal backend changed'
    stage=EXP/'phases'/a.phase_id;stage.mkdir(parents=True,exist_ok=False)
    write(stage/'state.json',{'status':'running','phase':a.phase,'seed':a.seed,'policy':a.policy,'backup':receipt})
    env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_HOME='/usr/local/cuda-12.4',
        TORCH_HOME='/var/tmp/qliu608/cv_final/cache/torch',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        TMPDIR=str(EXP/'runtime/tmp'),CUPY_CACHE_DIR=str(EXP/'runtime/cupy'),
        PART2_CUDA_MEMORY_FRACTION='.12' if a.phase=='evaluate' else '.18')
    for k in ['TMPDIR','CUPY_CACHE_DIR']:Path(env[k]).mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    try:
        if a.phase=='prepare':
            assert sha(BASE/'selection.json')==spec['selection_sha256'] and sha(BASE/'source_protocol.json')==spec['protocol_sha256']
            pr=read(BASE/'source_protocol.json');sel=read(BASE/'selection.json');names=sel['uniform']
            assert len(pr['full'])==244 and len(pr['test'])==35 and len(set(names))==10
            assert set(names)<=set(pr['full']) and not set(names)&set(pr['test'])
            for n,h in pr['sha256'].items():assert sha(Path(pr['image_dir'])/n)==h
            write(EXP/'source_protocol.json',pr);write(EXP/'selection.json',sel)
            write(EXP/'evaluation_manifest.json',{'source_images':pr['image_dir'],'reference_source':pr['reference_dir'],'sha256':pr['sha256']})
            for seed in [0,1,2]:
                for policy in POLICIES:
                    dest=EXP/f'seed{seed}'/policy;images=dest/'uniform/input/images';images.mkdir(parents=True,exist_ok=False)
                    for n in names:(images/n).symlink_to((Path(pr['image_dir'])/n).resolve(strict=True))
                    write(dest/'input_binding.json',{'seed':seed,'policy':policy,'input_names':names,'test_names':pr['test'],
                        'fresh_RGB_only_reconstruction':True,'no_provided_camera_parameters':True,'selection_sha256':spec['selection_sha256']})
            write(EXP/'eval_config.json',{'repo':spec['repo'],'frozen_sources':spec['frozen_backend'],
                'scenes':[{'name':'Re10k-1','manifest':str(EXP/'evaluation_manifest.json'),'manifest_sha256':sha(EXP/'evaluation_manifest.json'),
                    'full':pr['full'],'sparse':names,'test':pr['test']}]})
            old=BASE/'runtime/cupy'
            if old.is_dir():shutil.copytree(old,EXP/'runtime/cupy',dirs_exist_ok=True)
            write(EXP/'preregistered_comparison.json',spec['comparison'])
        elif a.phase=='prior':
            env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
            while True:
                available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
                if available>=8*1024**3:break
                print(json.dumps({'event':'waiting_CPU_memory','available_bytes':available}),flush=True);time.sleep(30)
            run([spec['python'],ROOT/'scripts/estimate_training_focal_prior.py','--experiment',EXP],env)
        else:
            assert a.seed in [0,1,2];prior=read(EXP/'focal_prior.json');f=prior['focal_px']
            assert prior['only_training_RGB_used'] and len(prior['source_images'])==10 and math.isfinite(f)
            if a.phase in ['train','evaluate']:
                assert a.policy in POLICIES;required=13000 if a.phase=='train' else 8000;stable=0
                write(stage/'state.json',{'status':'waiting_gpu','phase':a.phase,'seed':a.seed,'policy':a.policy})
                while stable<3:
                    free,util=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
                    stable=stable+1 if free>=required else 0
                    print(json.dumps({'event':'gpu_wait','free_mib':free,'utilization':util,'stable':stable}),flush=True)
                    if stable<3:time.sleep(10)
                assert shutil.disk_usage(EXP).free>768*1024**2
                write(stage/'state.json',{'status':'executing','phase':a.phase,'seed':a.seed,'policy':a.policy})
                dest=EXP/f'seed{a.seed}'/a.policy;model=dest/'uniform/model'
                if a.phase=='train':
                    flags=['--fix_focal'] if a.policy=='locked' else []
                    run([spec['python'],ROOT/'scripts/native_launch_part2_quality.py','--repo',spec['repo'],'--working_dir',spec['working_dir'],
                        '--megaloc_source',spec['megaloc_source'],'--displacement_floor_px','0','--refine_steps','300','1000',
                        '--seed',a.seed,'--min_displacement','.005','-s',dest/'uniform/input','-m',model,
                        '--da3_model_dir',spec['da3_model_dir'],'--viewer_mode','none','--test_hold','-1','--num_iterations','30',
                        '--init_focal',repr(f),*flags],env)
                else:
                    run([spec['python'],ROOT/'scripts/evaluate_part2_quality.py','--repo',spec['repo'],'--config',EXP/'eval_config.json',
                        '--scene','Re10k-1','--variant','sparse','--models',model,model/'refine_000300',model/'refine_001000',
                        '--output',dest/'evaluation/uniform','--vgg-cache','/var/tmp/qliu608/cv_final/cache/torch/hub/checkpoints'],env)
            else:
                records=[];counts={};registrations={}
                for policy in POLICIES:
                    dest=EXP/f'seed{a.seed}'/policy
                    out=subprocess.check_output([spec['python'],str(ROOT/'scripts/check_part2_optimizer_exports.py'),'--variants','uniform','--experiment',str(dest)],env=env,text=True)
                    check=json.loads(out);assert check['status']=='passed' and len(check['records'])==3
                    write(dest/'optimizer_export_validation.json',check);records+=check['records']
                    summary=read(dest/'uniform/model.summary.json');assert summary['state']=='completed'
                    assert summary['input_names']==read(EXP/'selection.json')['uniform']
                    assert bool(summary['original_args']['fix_focal'])==(policy=='locked')
                    assert summary['original_args']['init_focal']==f
                    assert summary['counts']['real_only']['gaussian_optimizer_step_successes']==1000
                    finals=[]
                    for rel in ['model','model/refine_000300','model/refine_001000']:
                        value=read(dest/'uniform'/rel/'metadata.json')['config']['f'];assert math.isfinite(value);finals.append(value)
                        if policy=='locked':assert abs(value-f)<2e-5,'Locked focal drifted'
                    counts[policy]=summary['counts'];registrations[policy]={'names':summary['registered_names'],
                        'count':len(summary['registered_names']),'focal_px':finals}
                write(EXP/f'seed{a.seed}/validation.json',{'status':'passed','optimizer_records':records,'counts':counts,'registration':registrations,
                    'mapping_budget_matched_between_new_arms':counts['init_only']['mapping']['gaussian_optimizer_step_successes']==counts['locked']['mapping']['gaussian_optimizer_step_successes'],
                    'native_deterministic_poses':False,'focal_prior_sha256':sha(EXP/'focal_prior.json')})
        write(stage/'completion.json',{'status':'complete','seconds_including_wait':time.monotonic()-started})
    except BaseException as e:
        write(stage/'completion.json',{'status':'failed','type':type(e).__name__,'error':str(e)});raise
if __name__=='__main__':main()
