"""Read-only scene diagnostic. No optimization or final-test RGB access."""
from pathlib import Path
import argparse,hashlib,json,os,sys,time
import numpy as np
from PIL import Image

ROOT=Path(os.environ.get('CV_PROJECT_ROOT', Path(__file__).resolve().parents[1]))
EXP=ROOT/'experiments/part3_reference_diagnostic_20261121_v2'
BASE=ROOT/'experiments/part3_main_controls_20261120'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import run_part3_server_checked_20261119 as g
from geometry_checks import rectify,project_reference,reference_support,fuse
SCENES=['Re10k-1','Dl3dv-2','Waymo-405841']
read=g.read;write=g.write;sha=g.sha


def source(scene):return BASE/scene/'control'
def png(path,array):g.tensor_image(array).save(path)
def loadpng(path):return np.asarray(Image.open(path).convert('RGB'),dtype=np.float32)/255
def plan(scene):return read(EXP/scene/'plan.json')


def prepare():
    from part1.geometry import read_model,transform_model,quaternion_to_matrix
    for scene in SCENES:
        folder=source(scene);p=read(folder/'protocol.json')
        init=np.load(folder/'initialization/imported_sparse_cameras.npz',allow_pickle=False)
        names=init['names'].tolist();assert names==p['keyframes']
        assert set(names)<=set(p['sparse']) and not set(names)&set(p['test'])
        mapping=read(folder/'evaluation_cameras.json')
        for f,h in p['reference_sha256'].items():assert sha(Path(p['reference_dir'])/f)==h
        aligned=transform_model(read_model(p['reference_dir']),mapping['scale'],np.array(mapping['rotation']),np.array(mapping['translation']))
        byname={im['name']:im for im in aligned['images'].values()}
        order={name:i for i,name in enumerate(p['all'])}
        intervals=np.rint(np.array([.2,.5,.8])*(len(names)-2)).astype(int).tolist()
        assert len(set(intervals))==3
        targets=[]
        for i in intervals:
            left,right=names[i:i+2];mid=(order[left]+order[right])/2
            pool=[n for n in p['full'] if n not in p['sparse'] and n not in p['test'] and order[left]<order[n]<order[right]]
            name=min(pool,key=lambda n:(abs(order[n]-mid),order[n]))
            assert p['pixel_sha256'][name] not in {p['pixel_sha256'][n] for n in p['sparse']+p['test']}
            im=byname[name];c=aligned['cameras'][im['camera_id']]
            if c['model']=='PINHOLE':fx,fy,cx,cy=c['params']
            elif c['model']=='SIMPLE_PINHOLE':fx,cx,cy=c['params'];fy=fx
            else:raise ValueError(c['model'])
            K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
            pose=np.eye(4);pose[:3,:3]=quaternion_to_matrix(im['qvec']);pose[:3,3]=im['tvec']
            size=(c['width'],c['height']);s=min(1.,512/max(size));gen=tuple(max(8,int(round(v*s/8))*8) for v in size)
            targets.append({'name':name,'reference_names':[left,right],'reference_indices':[i,i+1],
                'w2c':pose.tolist(),'K':g.resize_intrinsics(K,size,gen).tolist(),'size':gen,'original_size':size})
        cp=(folder/'models/initial/checkpoint.pth').resolve()
        out=EXP/scene;out.mkdir(exist_ok=False)
        np.savez_compressed(out/'sparse_cameras.npz',**{k:init[k] for k in init.files})
        item={'scene':scene,'targets':targets,'sparse_names':names,'sparse_input_count':len(names),
            'excluded_sparse_without_saved_camera':sorted(set(p['sparse'])-set(names)),
            'checkpoint':str(cp),'checkpoint_sha256':sha(cp),'protocol_sha256':sha(folder/'protocol.json'),
            'camera_alignment_sha256':sha(folder/'evaluation_cameras.json'),
            'source_config':str(cp.parents[3]/'config.json'),'image_dir':p['image_dir'],
            'rgb_sha256':{n:p['sha256'][n] for n in names+[x['name'] for x in targets]},
            'selection':'Three chronological keyframe intervals at 20/50/80 percent; nearest available full-training midpoint; independent of pixels/metrics',
            'boundary':'Development reference poses only for diagnostic target rendering; no test RGB; no model updates; never recycle these restored dev images as pseudo training',
            'metric_resolution':'Fixed refiner resolution, complete RGB, no metric masks/crops/color correction; not comparable with full-resolution final-test tables',
            'generation_seed':0,'fusion':'Visible reference-depth support, near-depth occlusion, equal support weights; no learned correspondence module'}
        assert Path(item['source_config']).is_file()
        write(out/'plan.json',item)
        print('PLAN',scene,[x['name'] for x in targets],flush=True)
    write(EXP/'protocol.json',{'version':1,'scenes':SCENES,'development_only':True,
        'frozen_before_generation':True,'no_training':True,'no_final_test_rgb':True,
        'primary_comparison':'2x2 Gaussian/DA3 reference depth and single/dual references',
        'secondary':'right-only, no-diffusion reprojection, relative real-reference gain gate',
        'depth_fusion_relative_tolerance':.1,'splat_surface_tolerance':.01,
        'gain_gate':'Keep only positive reference-error reduction; no tuned threshold',
        'scene_plan_sha256':{s:sha(EXP/s/'plan.json') for s in SCENES}})


def render(scene):
    import torch
    p=plan(scene);folder=source(scene);out=EXP/scene
    assert sha(p['checkpoint'])==p['checkpoint_sha256']
    g.gpu_guard(12,60);g.setup_cuda(0)
    g.EXPERIMENT=Path(p['source_config']).parent
    cfg=read(p['source_config']);model,_,_,_=g.model(folder,cfg,Path(p['checkpoint']))
    init=np.load(out/'sparse_cameras.npz',allow_pickle=False)
    da=np.load(out/'da3_depths.npz',allow_pickle=False)
    assert da['names'].tolist()==p['sparse_names']
    for target in p['targets']:
        sub=out/'views'/Path(target['name']).stem;sub.mkdir(parents=True,exist_ok=False)
        K=np.array(target['K']);pose=np.array(target['w2c']);size=tuple(target['size'])
        rgb,depth,alpha=g.render_geometry(model,g.camera(target['name'],K,pose,*size))
        png(sub/'before.png',rgb)
        data={'target_depth':depth,'target_alpha':alpha,'K':K,'w2c':pose}
        for side,i in zip(['left','right'],target['reference_indices']):
            name=p['sparse_names'][i];path=Path(p['image_dir'])/name
            assert sha(path)==p['rgb_sha256'][name]
            ref=loadpng(path);Kr=init['intrinsics'][i];Pr=init['w2c'][i]
            canonical,fov=rectify(ref,Kr,K,size)
            png(sub/f'reference_{side}.png',canonical)
            # Re-read RGB8 used by the refiner, so all comparisons use identical pixels.
            canonical=loadpng(sub/f'reference_{side}.png')
            _,gd,ga=g.render_geometry(model,g.camera(name,K,Pr,*size))
            gd=np.where((ga>=.5)&fov,gd,0).astype('float32')
            dd,dvalid=rectify(da['depth'][i],da['intrinsics'][i],K,size,nearest=True)
            dd=np.where(dvalid&fov&np.isfinite(dd)&(dd>0),dd,0).astype('float32')
            for kind,d in [('gs',gd),('da3',dd)]:
                assert (d>0).any() and np.isfinite(d).all()
                wr,z,support=project_reference(canonical,d,K,Pr,pose)
                data[f'{kind}_{side}_depth']=d;data[f'{kind}_{side}_warp']=wr
                data[f'{kind}_{side}_z']=z;data[f'{kind}_{side}_support']=support
            data[f'{side}_pose']=Pr
        np.savez_compressed(sub/'geometry.npz',**data)
    print('RENDERED',scene,len(p['targets']),flush=True)


def generate(scene):
    from part3.geoquery_adapter import FrozenGeoQuery
    from part3.protocol import geometry_consistency
    import torch
    p=plan(scene);out=EXP/scene
    g.gpu_guard(24,60);g.setup_cuda(0)
    refiner=FrozenGeoQuery(ROOT/'backends/geoquery',ROOT/'weights/part3/sd-turbo',
        ROOT/'weights/part3/GeoQuery/geoquery_window_size3_down1.pkl',
        expected_checkpoint_sha256='3ac78edb35ba267a19855b4041c8c07eef44f4c8df1cc5bd486843f86ae17ce1')
    for target in p['targets']:
        sub=out/'views'/Path(target['name']).stem;a=np.load(sub/'geometry.npz');before=loadpng(sub/'before.png')
        metadata={};saved={}
        for kind in ['gs','da3']:
            candidates=[];refs=[]
            for side in ['left','right']:
                ref=Image.open(sub/f'reference_{side}.png').convert('RGB');refs.append(np.asarray(ref,dtype=np.float32)/255)
                restored,details=refiner.restore(Image.open(sub/'before.png').convert('RGB'),ref,
                    a[f'{kind}_{side}_depth'],a['K'],a[f'{side}_pose'],a['w2c'],seed=0)
                restored.save(sub/f'{kind}_{side}.png');candidates.append(loadpng(sub/f'{kind}_{side}.png'))
                metadata[f'{kind}_{side}']=details
            warps=[a[f'{kind}_{side}_warp'] for side in ['left','right']]
            weights,count,warp=reference_support(warps,[a[f'{kind}_{s}_z'] for s in ['left','right']],
                                              [a[f'{kind}_{s}_support'] for s in ['left','right']])
            dual=fuse(before,candidates,weights);png(sub/f'{kind}_dual.png',dual)
            # Rectification-only control has the identical support/fallback.
            warp_result=np.where((count>0)[...,None],warp,before);png(sub/f'{kind}_warp.png',warp_result)
            before_error=sum(weights[j]*np.abs(before-warps[j]).mean(-1) for j in range(2))
            after_error=sum(weights[j]*np.abs(dual-warps[j]).mean(-1) for j in range(2))
            gain=(before_error>after_error)&(count>0)
            gated=np.where(gain[...,None],dual,before);png(sub/f'{kind}_gain.png',gated)
            # Existing single-reference gate retained for diagnostic auditing only.
            old,gate=geometry_consistency(refs[0],a['gs_left_depth'],a['K'],a['left_pose'],
                candidates[0],a['target_depth'],a['K'],a['w2c'],a['target_alpha'])
            saved[f'{kind}_old_gate']=old;saved[f'{kind}_support_count']=count;saved[f'{kind}_gain_gate']=gain
            saved[f'{kind}_reference_gain']=before_error-after_error
            metadata[kind]={'old_gate':gate,'support_fraction':float((count>0).mean()),
                'two_reference_support':float((count==2).mean()),'gain_gate_fraction':float(gain.mean()),
                'reference_disagreement_on_shared':float(np.abs(warps[0]-warps[1])[count==2].mean()) if (count==2).any() else None}
        np.savez_compressed(sub/'gates.npz',**saved);write(sub/'generation.json',metadata)
        print('GENERATED',scene,target['name'],flush=True)


def evaluate(scene):
    import torch,lpips
    p=plan(scene);out=EXP/scene
    g.gpu_guard(5,80);g.setup_cuda(0)
    from utils.loss_utils import ssim
    cache=Path(os.environ['TORCH_HOME'])/'hub/checkpoints'
    assert sha(cache/'vgg16-397923af.pth')=='397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0'
    assert sha(cache/'vgg.pth')=='a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868'
    net=lpips.LPIPS(net='vgg',version='0.1',model_path=str(cache/'vgg.pth'),verbose=False).float().eval().cuda()
    variants=['before']+[k+'_'+v for k in ['gs','da3'] for v in ['left','right','dual','warp','gain']]
    rows=[]
    def tensor(a):return torch.from_numpy(a.copy()).permute(2,0,1).float().cuda()
    with torch.inference_mode(),torch.autocast('cuda',enabled=False):
        for target in p['targets']:
            sub=out/'views'/Path(target['name']).stem;path=Path(p['image_dir'])/target['name']
            assert sha(path)==p['rgb_sha256'][target['name']]
            gt=Image.open(path).convert('RGB').resize(tuple(target['size']),Image.Resampling.BILINEAR);gt.save(sub/'development_gt.png')
            truth=loadpng(sub/'development_gt.png');t=tensor(truth)
            before=loadpng(sub/'before.png');base_error=((before-truth)**2).mean(-1)
            gates=np.load(sub/'gates.npz')
            for variant in variants:
                a=loadpng(sub/(variant+'.png'));x=tensor(a)
                row={'scene':scene,'name':target['name'],'variant':variant,
                    'PSNR':float(-10*torch.log10((x-t).square().mean())),
                    'SSIM':float(ssim(x,t)),'LPIPS':float(net((2*x-1)[None],(2*t-1)[None],normalize=False).mean())}
                edit=np.abs(a-before).mean(-1)>1/255;delta=base_error-((a-truth)**2).mean(-1)
                row.update(edited_fraction=float(edit.mean()),helpful_edited_pixels=int((edit&(delta>0)).sum()),
                           harmful_edited_pixels=int((edit&(delta<0)).sum()))
                kind=variant.split('_')[0]
                if variant in ['gs_left','da3_left','gs_dual','da3_dual']:
                    gate=(gates[kind+'_old_gate']>0 if variant.endswith('_left') else gates[kind+'_gain_gate'])
                    row['gate_audit']={'accepted_helpful':int((gate&edit&(delta>0)).sum()),'accepted_harmful':int((gate&edit&(delta<0)).sum()),
                        'rejected_helpful':int((~gate&edit&(delta>0)).sum()),'rejected_harmful':int((~gate&edit&(delta<0)).sum())}
                rows.append(row)
    means={v:{k:float(np.mean([x[k] for x in rows if x['variant']==v])) for k in ['PSNR','SSIM','LPIPS']} for v in variants}
    write(out/'metrics.json',{'development_only':True,'plan_sha256':sha(out/'plan.json'),'target_count':len(p['targets']),
        'rows':rows,'means':means,'protocol':'float32 RGB8, no AMP/TF32, full unmasked diagnostic-resolution RGB; fixed GS SSIM and LPIPS VGG v0.1',
        'limitations':['Three correlated development frames per scene','Reference cameras may contain error','Pixel error changes do not establish true 3D geometry','No reconstruction updates evaluated']})
    print('METRICS',scene,json.dumps(means),flush=True)


def validate():
    metrics={s:read(EXP/s/'metrics.json') for s in SCENES}
    for scene,m in metrics.items():
        assert m['target_count']==3 and len(m['rows'])==33
        assert m['plan_sha256']==sha(EXP/scene/'plan.json')
        for t in plan(scene)['targets']:
            sub=EXP/scene/'views'/Path(t['name']).stem
            assert len(read(sub/'generation.json'))==6
    write(EXP/'results.json',{'complete':True,'scenes':metrics,'development_only':True,'generation_calls':36,
        'evaluated_image_pairs':99,'model_updated':False})
    print('DIAGNOSTIC_COMPLETE 36 generations, 99 metric pairs, no model updates',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase');ap.add_argument('--scene');args=ap.parse_args()
    if args.phase=='prepare':prepare()
    elif args.phase=='validate':validate()
    else:globals()[args.phase](args.scene)
