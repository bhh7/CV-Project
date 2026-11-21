"""Matched round-one DA3 warp and reference-verified GeoQuery feedback."""
from pathlib import Path
import os, sys, json, shutil, subprocess, time, fcntl
import numpy as np
from PIL import Image

ROOT = Path(os.environ.get('CV_PROJECT_ROOT', Path(__file__).resolve().parents[1]))
EXP = ROOT / 'experiments/part3_feedback_20261121'
BASE = ROOT / 'experiments/part3_main_controls_20261120'
DEPTH = ROOT / 'experiments/part3_reference_diagnostic_20261121_v2'
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src'), str(Path(__file__).resolve().parent)]
import run_main_controls_20261120 as main
from geometry_checks import rectify, project_reference, reference_support, fuse
g = main.g
SCENES = ['Dl3dv-2','Waymo-405841']
BRANCHES = ['warp','gain']
read, write = g.read, g.write

def cpu_image(array):
    return Image.fromarray(np.uint8(np.clip(array,0,1)*255+0.5))

def branch_dir(scene, branch):
    return EXP / scene / branch

def setup(scene, branch):
    dest = branch_dir(scene, branch)
    old = BASE/scene/'gated'
    for rel in ['protocol.json','initialization','sparse_inputs','models/initial']:
        target = dest/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to((old/rel).resolve(strict=True))
        assert target.resolve()==(old/rel).resolve(strict=True)
    mapping=dest/'evaluation_cameras.json'
    if not mapping.exists(): shutil.copyfile(old/mapping.name, mapping)
    assert g.sha(mapping)==g.sha(old/mapping.name)
    return dest

def generate(scene, branch):
    dest=setup(scene, branch)
    output=dest/'generation/round1'
    output.mkdir(parents=True,exist_ok=True)
    original=BASE/scene/'gated/generation/round1'
    baseline=read(original/'observations.json')
    protocol=read(dest/'protocol.json')
    depth_path=DEPTH/scene/'da3_depths.npz'
    assert g.sha(depth_path)==read(EXP/'binding.json')['depths'][scene]
    init=np.load(dest/'initialization/imported_sparse_cameras.npz')
    da=np.load(depth_path)
    names=init['names'].tolist()
    assert names==da['names'].tolist()==protocol['keyframes']
    assert set(names)<=set(protocol['sparse']) and set(names).isdisjoint(protocol['test'])
    assert np.allclose(da['extrinsics'][:,:3], init['w2c'][:,:3], atol=1e-5)
    checkpoint=g.sha(dest/'models/initial/checkpoint.pth')
    assert len(baseline)==4 and all(x['source_checkpoint_sha256']==checkpoint for x in baseline)
    if branch=='gain':
        from part3.geoquery_adapter import FrozenGeoQuery
        wait_gpu(24)
        g.setup_cuda(0)
        refiner=FrozenGeoQuery(ROOT/'backends/geoquery', ROOT/'weights/part3/sd-turbo',
            ROOT/'weights/part3/GeoQuery/geoquery_window_size3_down1.pkl',
            expected_checkpoint_sha256='3ac78edb35ba267a19855b4041c8c07eef44f4c8df1cc5bd486843f86ae17ce1')
    observations=[]
    for entry in baseline:
        name=entry['id']
        target=output/name
        target.mkdir(exist_ok=True)
        original_image=Image.open(original/name/'render_before.png').convert('RGB')
        before=np.asarray(original_image,dtype=np.float32)/255
        K=np.asarray(entry['K']); pose=np.asarray(entry['w2c'])
        assert original_image.size==(entry['width'],entry['height'])
        warps=[]; depths=[]; masks=[]; candidates=[]
        for refname in entry['source_names']:
            i=names.index(refname)
            path=dest/'sparse_inputs/images'/refname
            assert g.sha(path)==protocol['sha256'][refname]
            real=np.asarray(Image.open(path).convert('RGB'),dtype=np.float32)/255
            rect,valid=rectify(real,init['intrinsics'][i],K,original_image.size)
            ref=cpu_image(rect)
            depth,dvalid=rectify(da['depth'][i],da['intrinsics'][i],K,original_image.size,nearest=True)
            depth=np.where(valid & dvalid & np.isfinite(depth) & (depth>0),depth,0).astype('float32')
            wr,z,mask=project_reference(np.asarray(ref,dtype=np.float32)/255,depth,K,init['w2c'][i],pose)
            warps.append(wr);depths.append(z);masks.append(mask)
            if branch=='gain':
                fixed,_=refiner.restore(original_image,ref,depth,K,init['w2c'][i],pose,seed=1)
                candidates.append(np.asarray(fixed,dtype=np.float32)/255)
        weights,count,warp=reference_support(warps,depths,masks)
        support=count>0
        if branch=='warp':
            mask=support
            color=warp
        else:
            color=fuse(before,candidates,weights)
            def residual(rgb):
                return sum(w*np.abs(rgb-ref).mean(-1) for w,ref in zip(weights,warps))
            mask=support & (residual(color)<residual(before))
        assert mask.mean()>=.01, (name,mask.mean())
        png=target/'generated.png'; weight_file=target/'weights.npy'
        cpu_image(np.where(mask[...,None],color,before)).save(png)
        np.save(weight_file,mask.astype('float32'))
        row={k:entry[k] for k in ('id','source_names','K','w2c','width','height','source_checkpoint_sha256')}
        observations.append(dict(row,accepted=True,image=str(png.relative_to(dest)),weights=str(weight_file.relative_to(dest)),
            generated_sha256=g.sha(png),weights_sha256=g.sha(weight_file), support_fraction=float(support.mean()),
            effective_fraction=float(mask.mean()),before_sha256=g.sha(original/name/'render_before.png')))
        print('PSEUDO',scene,branch,name,round(float(mask.mean()),4),flush=True)
    write(output/'observations.json',observations)

def wait_gpu(gib):
    print('WAIT_GPU',gib,'GiB',flush=True)
    g.gpu_guard(gib,60)

def optimize(scene,branch,phase):
    dest=setup(scene,branch)
    wait_gpu(12 if scene.startswith('Waymo') else 5)
    g.setup_cuda(0)
    main.install_import_bridge()
    g.EXPERIMENT=EXP
    cfg=read(EXP/'config.json')
    if phase=='train':
        main.paired.install_paired_train()
        g.train(dest,{**cfg,'_variant':branch},'generated1')
        generated=read(dest/'models/generated1/sampling.json')
        reference=read(BASE/scene/'gated/models/generated1/sampling.json')
        assert generated['updates']==reference['updates'] and generated['real_schedule']==reference['real_schedule']
    else:
        g.evaluate(dest,cfg,'generated1')
        measured=read(dest/'evaluation/generated1/metrics.json')
        other=read(BASE/scene/'gated/evaluation/generated1/metrics.json')
        assert measured['camera_mapping_sha256']==other['camera_mapping_sha256']
        assert [r['name'] for r in measured['per_image']]==[r['name'] for r in other['per_image']]
        print('HELDOUT',scene,branch,{k:measured[k] for k in ['count','PSNR','SSIM','LPIPS']},flush=True)

def queue():
    lock=(EXP/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for file,h in read(EXP/'binding.json')['sources'].items(): assert g.sha(ROOT/file)==h,file
    cfg=read(BASE/'config.json')
    cfg.update(experiment=EXP.name,feedback_branches=BRANCHES,feedback_rounds=1,
        supervision='DA3 two sparse refs; warp on visible support / fused seed-1 GeoQuery on strictly improved reference residual; binary masks; pseudo weight 0.1')
    write(EXP/'config.json',cfg)
    tasks=[('generate',s,'warp') for s in SCENES]
    for s in SCENES:
        tasks.extend([('train',s,'warp'),('evaluate',s,'warp'),('generate',s,'gain'),('train',s,'gain'),('evaluate',s,'gain')])
    for phase,scene,branch in tasks:
        key='_'.join([scene,branch,phase])
        done=EXP/(key+'.done')
        if done.exists():continue
        if shutil.disk_usage(EXP).free<2*1024**3:raise RuntimeError('Insufficient disk space')
        print('START',key,flush=True)
        with (EXP/(key+'.log')).open('a') as log:
            subprocess.run([sys.executable,'-u',__file__,phase,scene,branch],stdout=log,stderr=subprocess.STDOUT,check=True)
        done.touch()
        print('END',key,flush=True)
    rows=[]
    for s in SCENES:
        for b in ['control','gated',*BRANCHES]:
            folder=(BASE if b in ['control','gated'] else EXP)/s/b
            metrics=read(folder/'evaluation'/('control1' if b=='control' else 'generated1')/'metrics.json')
            rows.append(dict(scene=s,branch=b,**{k:metrics[k] for k in ['count','PSNR','SSIM','LPIPS','model_sha256']}))
    write(EXP/'results.json',rows)
    print('QUEUE_FINISHED',flush=True)

if __name__=='__main__':
    if len(sys.argv)==1:queue()
    elif sys.argv[1]=='generate':generate(*sys.argv[2:])
    else:optimize(sys.argv[2],sys.argv[3],sys.argv[1])
