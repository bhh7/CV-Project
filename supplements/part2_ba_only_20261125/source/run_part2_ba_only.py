"""Predeclared camera-update-path ablation; BA estimates poses, photometric pose LR is zero."""
import argparse,json,math,os,shutil,subprocess,time
from pathlib import Path
from run_part2_focal_stability_resource_v2 import read,write,sha,run
ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'experiments/part2_ba_only_20261125_v1'
BASE=ROOT/'experiments/part2_quality_multiseed_20261125_v1'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',required=True,choices=['prepare','train','evaluate','validate'])
    ap.add_argument('--seed',type=int,choices=[0,1,2]);ap.add_argument('--receipt',type=Path,required=True);ap.add_argument('--phase-id',required=True);a=ap.parse_args()
    receipt=read(a.receipt);assert receipt['phase_id']==a.phase_id and receipt['crc_verified'] and receipt['snapshot_status']=='snapshot_complete'
    for rel,h in receipt['source_sha256'].items():assert sha(ROOT/rel)==h
    spec=read(EXP/'spec.json')
    for rel,h in spec['da3_sha256'].items():assert sha(Path(spec['da3_model_dir'])/rel)==h
    for name,h in spec['readonly_asset_sha256'].items():assert sha(name)==h
    for row in spec['frozen_backend']:assert sha(row['path'])==row['sha256']
    for name,h in spec['native_dependency_sha256'].items():assert sha(name)==h
    phase=EXP/'phases'/a.phase_id;phase.mkdir(parents=True,exist_ok=False);write(phase/'state.json',{'status':'running','phase':a.phase,'seed':a.seed,'backup':receipt})
    env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_HOME='/usr/local/cuda-12.4',TORCH_HOME='/var/tmp/qliu608/cv_final/cache/torch',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TMPDIR=str(EXP/'runtime/tmp'),CUPY_CACHE_DIR=str(EXP/'runtime/cupy'),
        PART2_CUDA_MEMORY_FRACTION='.12' if a.phase=='evaluate' else '.18')
    for k in ['TMPDIR','CUPY_CACHE_DIR']:Path(env[k]).mkdir(parents=True,exist_ok=True)
    began=time.monotonic()
    try:
        if a.phase=='prepare':
            assert sha(BASE/'source_protocol.json')==spec['protocol_sha256'] and sha(BASE/'selection.json')==spec['selection_sha256']
            pr=read(BASE/'source_protocol.json');sel=read(BASE/'selection.json');names=sel['uniform']
            assert len(names)==10 and len(pr['test'])==35 and set(names)<=set(pr['full']) and not set(names)&set(pr['test'])
            for n,h in pr['sha256'].items():assert sha(Path(pr['image_dir'])/n)==h
            write(EXP/'source_protocol.json',pr);write(EXP/'selection.json',sel);write(EXP/'preregistered_comparison.json',spec['comparison'])
            write(EXP/'evaluation_manifest.json',{'source_images':pr['image_dir'],'reference_source':pr['reference_dir'],'sha256':pr['sha256']})
            write(EXP/'eval_config.json',{'repo':spec['repo'],'frozen_sources':spec['frozen_backend'],
                'scenes':[{'name':'Re10k-1','manifest':str(EXP/'evaluation_manifest.json'),'manifest_sha256':sha(EXP/'evaluation_manifest.json'),
                    'full':pr['full'],'sparse':names,'test':pr['test']}]})
            for seed in [0,1,2]:
                dest=EXP/f'seed{seed}';images=dest/'uniform/input/images';images.mkdir(parents=True,exist_ok=False)
                for name in names:(images/name).symlink_to((Path(pr['image_dir'])/name).resolve(strict=True))
                write(dest/'input_binding.json',{'seed':seed,'input_names':names,'test_names':pr['test'],
                    'fresh_RGB_only':True,'provided_camera_parameters':False,'only_camera_update_change':'native lr_poses=0; BA remains enabled'})
            old=Path('/var/tmp/qliu608/cv_final/experiments/part2_quality_20261125_v6/cupy_cache')
            if old.is_dir():shutil.copytree(old,EXP/'runtime/cupy',dirs_exist_ok=True)
        else:
            assert a.seed in [0,1,2];dest=EXP/f'seed{a.seed}';model=dest/'uniform/model'
            if a.phase in ['train','evaluate']:
                required=13000 if a.phase=='train' else 8000;stable=0
                write(phase/'state.json',{'status':'waiting_gpu','phase':a.phase,'seed':a.seed})
                while stable<3:
                    free,util=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(','))
                    stable=stable+1 if free>=required else 0;print(json.dumps({'event':'gpu_wait','free_mib':free,'utilization':util,'stable':stable}),flush=True)
                    if stable<3:time.sleep(10)
                assert shutil.disk_usage(EXP).free>768*1024**2;write(phase/'state.json',{'status':'executing','phase':a.phase,'seed':a.seed})
                if a.phase=='train':
                    run([spec['python'],ROOT/'scripts/native_launch_part2_quality.py','--repo',spec['repo'],'--working_dir',spec['working_dir'],
                        '--megaloc_source',spec['megaloc_source'],'--displacement_floor_px','0','--refine_steps','300','1000',
                        '--seed',a.seed,'--min_displacement','.005','-s',dest/'uniform/input','-m',model,'--da3_model_dir',spec['da3_model_dir'],
                        '--viewer_mode','none','--test_hold','-1','--num_iterations','30','--lr_poses','0'],env)
                else:
                    run([spec['python'],ROOT/'scripts/evaluate_part2_quality.py','--repo',spec['repo'],'--config',EXP/'eval_config.json',
                        '--scene','Re10k-1','--variant','sparse','--models',model,model/'refine_000300',model/'refine_001000',
                        '--output',dest/'evaluation/uniform','--vgg-cache','/var/tmp/qliu608/cv_final/cache/torch/hub/checkpoints'],env)
            else:
                out=subprocess.check_output([spec['python'],str(ROOT/'scripts/check_part2_optimizer_exports.py'),'--variants','uniform','--experiment',str(dest)],env=env,text=True)
                check=json.loads(out);assert check['status']=='passed' and len(check['records'])==3
                write(dest/'optimizer_export_validation.json',check);summary=read(dest/'uniform/model.summary.json')
                assert summary['state']=='completed' and summary['original_args']['lr_poses']==0
                assert not summary['original_args']['deterministic_poses'] and not summary['original_args']['fix_focal']
                assert summary['original_args']['init_focal']==-1 and summary['input_names']==read(EXP/'selection.json')['uniform']
                assert summary['counts']['real_only']['gaussian_optimizer_step_successes']==1000
                assert math.isfinite(read(model/'metadata.json')['config']['f'])
                write(dest/'validation.json',{'status':'passed','counts':summary['counts'],'registered_names':summary['registered_names'],
                    'native_photometric_pose_path_disabled':True,'bootstrap_and_incremental_BA_remain_enabled':True,
                    'note':'lr_poses=0 also selects native plain-Rt storage instead of differentiable6D camera parameters; this is a camera-update-path ablation.'})
        write(phase/'completion.json',{'status':'complete','seconds_including_wait':time.monotonic()-began})
    except BaseException as e:
        write(phase/'completion.json',{'status':'failed','type':type(e).__name__,'error':str(e)});raise
if __name__=='__main__':main()
