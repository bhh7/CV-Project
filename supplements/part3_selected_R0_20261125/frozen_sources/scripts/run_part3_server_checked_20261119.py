"""Run one backed-up Part 3 phase; inputs/results of Part 1 are read-only.

Every invocation requires a receipt produced by the local controller. Training
and generation only open frozen sparse RGBs and predicted cameras. The evaluate
phase alone reads reference cameras and held-out RGBs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
GS = Path('/var/tmp/qliu608/cv_final/backends/gaussian-splatting')
OMEGA = Path('/var/tmp/qliu608/cv_final/weights/vggt_omega_1b_416_reproduce.pt')
EXPERIMENT = ROOT / 'experiments/part3_i3dgs_geoquery_v1'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def gpu_guard(minimum_gib=24, maximum_utilization=60):
    """Wait for spare shared resources; never signal another process."""
    stable = 0
    while stable < 3:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free,utilization.gpu',
                                       '--format=csv,noheader,nounits'], text=True)
        free, util = [int(v.strip()) for v in out.strip().split(',')]
        stable = stable+1 if free >= minimum_gib*1024 and util <= maximum_utilization else 0
        print(json.dumps({'event':'gpu_wait', 'free_mib':free, 'utilization':util,
                          'stable_samples':stable, 'utc':now()}), flush=True)
        if stable < 3:
            time.sleep(10)


def setup_cuda(seed=0):
    os.environ.setdefault('TORCH_HOME', '/var/tmp/qliu608/cv_final/cache/torch')
    os.environ.setdefault('CUDA_HOME', '/usr/local/cuda-12.4')
    import numpy as np
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.48)
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('Seed must be an integer in [0, 2**32)')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    sys.path.insert(0, str(GS))
    if sha(GS/'utils/loss_utils.py') != 'e4c69eca823525d3057c5441953c5b7c83ddb21d579039d7e82cdb13d35d3455':
        raise ValueError('Pinned standard 3DGS SSIM source differs')
    install_checked_renderer()


def install_checked_renderer():
    """Use the pinned rasterizer with a finite check BEFORE its internal clamp.

    Execute an isolated module copy; never modify the shared backend on disk.
    """
    from types import ModuleType
    source_path = GS/'gaussian_renderer/__init__.py'
    if sha(source_path) != 'a25cf5fdb22cd8757fb2a1e37b75352042d65b16138a9fa6243f8616ca1369b8':
        raise ValueError('Pinned Gaussian renderer source differs')
    source = source_path.read_text()
    old = '    rendered_image = rendered_image.clamp(0, 1)'
    if source.count(old) != 1:
        raise ValueError('Unexpected renderer clamp site')
    checked = "    if not torch.isfinite(rendered_image).all():\n        raise FloatingPointError('Nonfinite raw rasterized RGB before renderer clamp')\n" + old
    module = ModuleType('gaussian_renderer')
    module.__file__ = str(source_path)
    exec(compile(source.replace(old, checked), str(source_path)+'[checked]', 'exec'), module.__dict__)
    sys.modules['gaussian_renderer'] = module


def config():
    return {'schema':1, 'experiment':'part3_i3dgs_geoquery_v1',
            'route':'Frozen existing Part2 i3dgs sparse leaf export + GeoQuery + Gaussian refinement',
            'scenes':['Dl3dv-2', 'Re10k-1', 'Waymo-405841'],
            'baseline_steps':0, 'round_steps':2000, 'rounds':2, 'seed':0,
            'position_lr_max_steps':4000, 'densify_until':0, 'max_gaussians':180000,
            'pseudo_weight':.1, 'pseudo_step_fraction':.25, 'targets_per_round':4,
            'generated_long_edge':512, 'minimum_accepted_pixel_fraction':.01,
            'consistency':{'min_alpha':.5,'relative_depth':.1,'max_photo':.25},
            'reference_depth':'Current reconstructed Gaussian expected camera-Z and alpha; training views only',
            'test_protocol':'Original fixed test names/resolution; single sparse-train global Sim3; no test optimization',
            'metrics':'float32 full RGB; mean per-image PSNR; GS Gaussian11 sigma1.5 zero-pad5 SSIM; LPIPS VGG v0.1 explicit 2*x-1 normalize=False',
            'control':'Same frozen sparse leaf export; real-only continuation at 2000/4000 updates',
            'part2_status':'Reuse user-authorized teammate Part2 i3dgs models and exact original sparse input history',
            'import_policy':'All hierarchy leaves, same global raw Gaussian parameters, SH layout conversion only; hierarchy LOD replaced by fixed finest leaf set',
            'optimizer_policy':'Part2 saved scene has no Adam history; initialize fresh Adam for all Part3 branches identically',
            'no_generation_improvement_guaranteed':True}


def prepare(args):
    from part3.protocol import build_protocol
    EXPERIMENT.mkdir(parents=True, exist_ok=True)
    cfg_path = EXPERIMENT/'config.json'
    cfg = config()
    if cfg_path.exists():
        if read(cfg_path) != cfg:
            raise ValueError('Frozen configuration changed')
    else:
        write(cfg_path, cfg)
    for scene in cfg['scenes']:
        dest = EXPERIMENT/scene
        protocol_path = dest/'protocol.json'
        if protocol_path.exists():
            print('EXISTING_PROTOCOL', scene, sha(protocol_path), flush=True)
            continue
        if scene.startswith('Re10k'):
            source_plan = EXPERIMENT/'source_models/Re10k-1/frozen_scene_plan.json'
            if sha(source_plan) != '52f2bcf676751d4ea3d03ab00128390fbbd520e8656a184c748da8be1f8db01a':
                raise ValueError('Official dense Re10k frozen scene plan differs')
            manifest = read(source_plan)['scenes']['Re10k-1-official-dense']
            image_dir = ROOT/'datasets/Re10k-1-author-holdout8-v1/images'
            reference = ROOT/'datasets/Re10k-1-author-holdout8-v1/sparse/0'
            stride = 30
        else:
            source_plan = Path('/var/tmp/qliu608/cv_final/workspaces')/scene/'manifest.json'
            manifest = read(source_plan)
            image_dir = Path(manifest['source_images'])
            reference = Path(manifest['reference_source'])
            stride = 10 if scene.startswith('Waymo') else 30
        protocol = build_protocol(scene, manifest, image_dir, reference, stride)
        source_dir=EXPERIMENT/'source_models'/scene
        input_manifest=read(source_dir/'input_manifest.json')
        sparse=input_manifest['train']
        if input_manifest['test_excluded'] != protocol['test'] or not set(sparse).issubset(protocol['full']):
            raise ValueError('Existing Part2 split differs from frozen original targets')
        if any(input_manifest['file_sha256'][n]!=protocol['sha256'][n] for n in sparse):
            raise ValueError('Existing Part2 sparse input bytes differ')
        meta=read(source_dir/'model/metadata.json')
        keyframes=[k['info']['name'] for k in meta['keyframes']]
        if not set(keyframes).issubset(sparse) or any(k['info']['is_test'] for k in meta['keyframes']):
            raise ValueError('Saved keyframes are not sparse training views')
        protocol['sparse']=sparse
        protocol['keyframes']=keyframes
        protocol['counts']['sparse']=len(sparse)
        protocol['counts']['saved_keyframes']=len(keyframes)
        protocol['split_policy']='Preserve exact existing Part2 sparse/train/test lists, original all-list stride, offset and missing keyframes'
        protocol['offset']=input_manifest['offset']
        protocol['part2_source_manifest_sha256']=sha(source_dir/'input_manifest.json')
        protocol['part2_model_metadata_sha256']=sha(source_dir/'model/metadata.json')
        protocol.update(source_manifest=str(source_plan), source_manifest_sha256=sha(source_plan),
                        frozen_utc=now(), config_sha256=sha(cfg_path))
        train = dest/'sparse_inputs/images'
        train.mkdir(parents=True, exist_ok=False)
        for name in protocol['sparse']:
            (train/name).symlink_to(image_dir/name)
        write(protocol_path, protocol)
        print(json.dumps({'event':'protocol_frozen','scene':scene, **protocol['counts'],
                          'protocol_sha256':sha(protocol_path)}),flush=True)


def initialize(folder, cfg):
    import numpy as np
    from part3.i3dgs_import import export_i3dgs_leaves,parse_i3dgs_training_cameras
    protocol = read(folder/'protocol.json')
    images = folder/'sparse_inputs/images'
    if sorted(p.name for p in images.iterdir()) != sorted(protocol['sparse']):
        raise ValueError('Sparse initialization input directory changed')
    for name in protocol['sparse']:
        if sha(images/name) != protocol['sha256'][name]:
            raise ValueError('Sparse image changed: '+name)
    output = folder/'initialization/imported_sparse_cameras.npz'
    output.parent.mkdir(parents=True, exist_ok=True)
    source_dir=EXPERIMENT/'source_models'/folder.name/'model'
    if sha(source_dir/'metadata.json')!=protocol['part2_model_metadata_sha256']:
        raise ValueError('Frozen source model metadata changed')
    records=read(EXPERIMENT/'source_models/source_manifest.json')
    for item in records:
        if item['scene']==folder.name and sha(EXPERIMENT/'source_models'/item['path'])!=item['sha256']:
            raise ValueError('Frozen Part2 source artifact changed')
    imported=export_i3dgs_leaves(source_dir/'hierarchy.ply',output.parent/'imported_leaves.ply',output.parent/'leaf_conversion.json')
    cameras=parse_i3dgs_training_cameras(source_dir/'metadata.json')
    names=[c['name'] for c in cameras]
    if names!=protocol['keyframes']:raise ValueError('Saved training camera order differs')
    intrinsics=[];sizes=[]
    for c in cameras:
        size=protocol['dimensions'][c['name']]
        w,h=size['width'],size['height'];sx,sy=w/c['width'],h/c['height']
        K=np.asarray(c['K'],dtype=np.float64).copy()
        K[0]*=sx;K[1]*=sy;K[0,2]+=(sx-1)/2;K[1,2]+=(sy-1)/2
        intrinsics.append(K);sizes.append((w,h))
    np.savez_compressed(output,names=np.asarray(names),w2c=np.asarray([c['w2c'] for c in cameras]),
                        intrinsics=np.asarray(intrinsics),image_sizes=np.asarray(sizes))
    write(output.with_suffix('.json'),{'source':'Existing Part2 i3dgs sparse model; no pose re-estimation',
          'import':imported,'cameras':cameras,'intrinsics_policy':'Scale saved K to original real RGB resolution using PIL pixel centers',
          'nominal_input_count':len(protocol['sparse']),'saved_training_cameras':len(cameras),
          'missing_saved_pose_names':[n for n in protocol['sparse'] if n not in names]})
    files=[output,output.with_suffix('.json'),output.parent/'imported_leaves.ply',output.parent/'leaf_conversion.json']
    write(output.parent/'initialization_manifest.json',{p.name:sha(p) for p in files})
    gaussians,_,_,extent=model(folder,cfg)
    save_model(folder,folder/'models/initial',gaussians,0,extent,None)
    print(json.dumps({'event':'existing_sparse_model_imported','scene':folder.name,'nominal_sparse':len(protocol['sparse']),
                      'saved_training_cameras':len(cameras),'leaf_count':len(gaussians.get_xyz),'training_updates':0}),flush=True)


def verify_initialization(folder):
    for name,digest in read(folder/'initialization/initialization_manifest.json').items():
        if sha(folder/'initialization'/name)!=digest:
            raise ValueError('Frozen imported model/camera artifact changed: '+name)


def optimization(cfg):
    from arguments import OptimizationParams
    parser = argparse.ArgumentParser()
    group = OptimizationParams(parser)
    opt = group.extract(parser.parse_args([]))
    opt.iterations = cfg['baseline_steps'] + 2*cfg['round_steps']
    opt.position_lr_max_steps = cfg['position_lr_max_steps']
    opt.densify_until_iter = cfg['densify_until']
    opt.depth_l1_weight_init = opt.depth_l1_weight_final = 0.
    return opt


def pipe():
    return SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False,
                           debug=False, antialiasing=False)


def require_finite(value, label):
    import numpy as np
    import torch
    okay = torch.isfinite(value).all().item() if torch.is_tensor(value) else np.isfinite(value).all()
    if not okay:
        raise FloatingPointError('Nonfinite ' + label)
    return value


def resize_intrinsics(K, original_size, target_size):
    """PIL pixel-center coordinates: u_new = (u_old + .5)*scale - .5."""
    import numpy as np
    K = np.asarray(K, dtype=np.float64).copy()
    require_finite(K, 'intrinsics')
    ow, oh = original_size
    width, height = target_size
    if min(ow, oh, width, height) <= 0 or K.shape != (3, 3):
        raise ValueError('Invalid image dimensions or intrinsics')
    sx, sy = width/ow, height/oh
    K[0] *= sx
    K[1] *= sy
    K[0, 2] += (sx-1)/2
    K[1, 2] += (sy-1)/2
    return K


def camera(name, K, w2c, width, height, image=None):
    import numpy as np
    from PIL import Image
    from scene.cameras import Camera
    from part1.gs_entry import projection_offsets
    K, w2c = np.asarray(K), np.asarray(w2c)
    require_finite(K, 'camera K')
    require_finite(w2c, 'camera w2c')
    if image is None:
        image = Image.new('RGB', (width, height))
    if image.size != (width,height):
        raise ValueError('No automatic camera/image resizing is allowed')
    c = Camera((width,height), 0, w2c[:3,:3].T, w2c[:3,3],
               2*math.atan(width/(2*K[0,0])), 2*math.atan(height/(2*K[1,1])),
               None, image, None, name, 0, data_device='cpu')
    c.projection_matrix[2,0], c.projection_matrix[2,1] = projection_offsets(K[0,2],K[1,2],width,height)
    c.full_proj_transform = c.world_view_transform @ c.projection_matrix
    return c


def real_cameras(folder):
    import numpy as np
    from PIL import Image
    protocol = read(folder/'protocol.json')
    verify_initialization(folder)
    with np.load(folder/'initialization/imported_sparse_cameras.npz', allow_pickle=False) as a:
        names = a['names'].tolist()
        if names != protocol['keyframes'] or any(len(a[k])!=len(names) for k in ['w2c','intrinsics','image_sizes']):
            raise ValueError('Predicted sparse cameras differ from frozen inputs')
        result = []
        for name,K,w2c,(width,height) in zip(names,a['intrinsics'],a['w2c'],a['image_sizes']):
            if sha(folder/'sparse_inputs/images'/name)!=protocol['sha256'][name]:
                raise ValueError('Sparse training RGB changed')
            with Image.open(folder/'sparse_inputs/images'/name) as img:
                result.append(camera(name,K,w2c,int(width),int(height),img.copy()))
        return result


def model(folder, cfg, previous=None):
    import numpy as np
    import torch
    from scene.gaussian_model import GaussianModel
    from utils.graphics_utils import BasicPointCloud
    from part1.foundation import _sha256
    gaussians = GaussianModel(3, 'default')
    opt = optimization(cfg)
    verify_initialization(folder)
    names = read(folder/'protocol.json')['keyframes']
    gaussians._exposure = torch.nn.Parameter(torch.eye(3,4,device='cuda')[None].repeat(len(names),1,1))
    gaussians.exposure_mapping = {n:i for i,n in enumerate(names)}
    gaussians.pretrained_exposures = None
    if previous is None:
        with np.load(folder/'initialization/imported_sparse_cameras.npz',allow_pickle=False) as a:
            centers = np.linalg.inv(a['w2c'])[:,:3,3]
            extent = max(float(np.linalg.norm(centers-centers.mean(0),axis=1).max())*1.1,1e-3)
        gaussians.load_ply(str(folder/'initialization/imported_leaves.ply'),use_train_test_exp=False)
        gaussians.spatial_lr_scale=extent
        gaussians.max_radii2D=torch.zeros(len(gaussians.get_xyz),device='cuda',dtype=torch.float32)
        gaussians.training_setup(opt)
        return gaussians,opt,0,extent
    # Only this account's explicitly saved checkpoint is deserialized.
    checkpoint = torch.load(previous,map_location='cuda',weights_only=False)
    if checkpoint['protocol_sha256'] != sha(folder/'protocol.json') or checkpoint['config_sha256'] != sha(EXPERIMENT/'config.json'):
        raise ValueError('Checkpoint input/config provenance differs')
    if checkpoint['initialization_manifest_sha256']!=sha(folder/'initialization/initialization_manifest.json'):
        raise ValueError('Checkpoint initial model/cameras changed')
    gaussians.restore(checkpoint['gaussian_capture'],opt)
    if 'rng' in checkpoint:
        random.setstate(checkpoint['rng']['python'])
        np.random.set_state(checkpoint['rng']['numpy'])
        torch.set_rng_state(checkpoint['rng']['torch'].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint['rng']['cuda']])
    return gaussians,opt,int(checkpoint['iteration']),float(checkpoint['extent'])


def save_model(folder, dest, gaussians, iteration, extent, previous):
    import numpy as np
    import torch
    dest.mkdir(parents=True,exist_ok=True)
    checkpoint = dest/'checkpoint.pth'
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    torch.cuda.synchronize()
    for name in ['_xyz', '_features_dc', '_features_rest', '_scaling', '_rotation', '_opacity']:
        require_finite(getattr(gaussians, name), 'checkpoint ' + name)
    for state in gaussians.optimizer.state.values():
        for name, value in state.items():
            if torch.is_tensor(value):
                require_finite(value, 'optimizer ' + name)
    torch.save({'schema':1,'gaussian_capture':gaussians.capture(),'iteration':iteration,'extent':extent,
        'protocol_sha256':sha(folder/'protocol.json'),'config_sha256':sha(EXPERIMENT/'config.json'),
        'initialization_manifest_sha256':sha(folder/'initialization/initialization_manifest.json'),
        'previous_checkpoint_sha256':sha(previous) if previous else None,
        'exposure_policy':'Disabled; identity, not optimized',
        'rng':{'python':random.getstate(),'numpy':np.random.get_state(),
               'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}},checkpoint)
    gaussians.save_ply(str(dest/'point_cloud.ply'))
    write(dest/'model_manifest.json',{'iteration':iteration,'gaussians':len(gaussians.get_xyz),
          'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in [checkpoint,dest/'point_cloud.ply']},
          'recovery_semantics':'Gaussian parameters, Adam state, densification statistics, global step, camera scale and CPU/CUDA RNG; fixed input/camera files archived separately'})


def branch_path(folder, stage):
    return folder/'models'/stage/'checkpoint.pth'


def train(folder, cfg, stage, *, diagnostic_stop_iteration=None):
    import numpy as np
    import torch
    from PIL import Image
    from gaussian_renderer import render
    from utils.loss_utils import l1_loss, ssim
    if stage == 'initial':
        previous, end = None,cfg['baseline_steps']
    else:
        round_index = int(stage[-1])
        prev_stage = ('initial' if round_index==1 else
                      ('control' if stage.startswith('control') else 'generated')+str(round_index-1))
        previous = branch_path(folder,prev_stage)
        end = cfg['baseline_steps']+round_index*cfg['round_steps']
    if diagnostic_stop_iteration is not None:
        if not isinstance(diagnostic_stop_iteration, int) or not 0 < diagnostic_stop_iteration <= end:
            raise ValueError('Invalid diagnostic stop iteration')
        end = diagnostic_stop_iteration
    dest = folder/'models'/stage
    if dest.exists():
        raise FileExistsError('Never overwrite a training attempt: '+str(dest))
    cameras = real_cameras(folder)
    gaussians,opt,start,extent = model(folder,cfg,previous)
    if end < start:
        raise ValueError('Training endpoint precedes checkpoint iteration')
    pseudo = []
    if stage.startswith('generated'):
        for r in range(1,int(stage[-1])+1):
            observations=read(folder/f'generation/round{r}/observations.json')
            if not any(item['accepted'] for item in observations):
                raise RuntimeError('Each generative round requires newly accepted views')
            for item in observations:
                if item['accepted']:
                    if sha(folder/item['image']) != item['generated_sha256'] or sha(folder/item['weights']) != item['weights_sha256']:
                        raise ValueError('Generated observation or confidence changed')
                    with Image.open(folder/item['image']) as img:
                        c=camera(item['id'],item['K'],item['w2c'],*img.size,img.copy())
                    weights=torch.from_numpy(np.load(folder/item['weights'])).to('cuda')[None]
                    require_finite(weights, 'pseudo weights')
                    if (weights < 0).any() or (weights > 1).any() or weights.sum() <= 0:
                        raise ValueError('Pseudo weights must be in [0,1] with positive support')
                    pseudo.append((c,weights))
        if not pseudo:
            raise RuntimeError('No consistent generated observation survived; preserve failure, do not claim a completed generative round')
    bg=torch.zeros(3,device='cuda',dtype=torch.float32)
    started=time.perf_counter()
    losses=[]
    real_updates = pseudo_updates = 0
    # The historical schedule is one pseudo update every four global steps.
    if float(cfg['pseudo_step_fraction']) != .25:
        raise ValueError('This runner implements only pseudo_step_fraction=.25')
    dest.mkdir(parents=True,exist_ok=False)
    for iteration in range(start+1,end+1):
        gaussians.update_learning_rate(iteration)
        if iteration%1000==0:
            gaussians.oneupSHdegree()
        use_pseudo=bool(pseudo) and iteration%4==0
        if use_pseudo:
            c,weights=pseudo[(iteration//4)%len(pseudo)]
        else:
            c=random.choice(cameras)
        pkg=render(c,gaussians,pipe(),bg,separate_sh=False,use_trained_exp=False)
        image,gt=pkg['render'],c.original_image.cuda()
        require_finite(image, 'raw training render')
        if use_pseudo:
            pseudo_updates += 1
        else:
            real_updates += 1
        if use_pseudo:
            loss=cfg['pseudo_weight']*((image-gt).abs()*weights).sum()/(weights.sum()*3).clamp_min(1e-8)
        else:
            loss=(1-opt.lambda_dssim)*l1_loss(image,gt)+opt.lambda_dssim*(1-ssim(image,gt))
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        with torch.no_grad():
            if iteration < opt.densify_until_iter:
                visible=pkg['visibility_filter']
                gaussians.max_radii2D[visible]=torch.maximum(gaussians.max_radii2D[visible],pkg['radii'][visible])
                gaussians.add_densification_stats(pkg['viewspace_points'],visible)
                if iteration>opt.densify_from_iter and iteration%opt.densification_interval==0 and len(gaussians.get_xyz)<cfg['max_gaussians']:
                    gaussians.densify_and_prune(opt.densify_grad_threshold,.005,extent,
                        20 if iteration>opt.opacity_reset_interval else None,pkg['radii'])
                if iteration%opt.opacity_reset_interval==0:
                    gaussians.reset_opacity()
            # The last scheduled iteration is a real optimizer update too.
            gaussians.optimizer.step()
            gaussians.optimizer.zero_grad(set_to_none=True)
        if iteration%100==0 or iteration==end:
            row={'iteration':iteration,'loss':float(loss),'gaussians':len(gaussians.get_xyz),'pseudo':use_pseudo}
            losses.append(row)
            print(json.dumps({'event':'train','scene':folder.name,'stage':stage,**row}),flush=True)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-started
    save_model(folder,dest,gaussians,end,extent,previous)
    write(dest/'training.json',{'start':start,'end':end,'updates':end-start,'elapsed_seconds':elapsed,
          'real_updates':real_updates,'pseudo_updates':pseudo_updates,'sampling_policy':'global_iteration_mod4; historical v1',
          'pseudo_observations':len(pseudo),'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
          'loss_samples':losses,'fixed_estimated_cameras':True,'test_rgb_read':False})


def render_geometry(gaussians, c):
    """Get expected camera-Z depth/alpha via an auxiliary color raster pass."""
    import torch
    from gaussian_renderer import render
    bg=torch.zeros(3,device='cuda')
    with torch.no_grad():
        rgb=render(c,gaussians,pipe(),bg,separate_sh=False)['render']
        require_finite(rgb, 'raw geometry RGB')
        xyz=gaussians.get_xyz
        require_finite(xyz, 'Gaussian xyz')
        z=(xyz@c.world_view_transform[:3,:3]+c.world_view_transform[3,:3])[:,2]
        require_finite(z, 'camera Z')
        maximum=z.clamp_min(0).max().clamp_min(1.)*1.01
        colors=torch.stack((z.clamp_min(0)/maximum,torch.ones_like(z),torch.zeros_like(z)),dim=1)
        aux=render(c,gaussians,pipe(),bg,override_color=colors,separate_sh=False)['render']
        require_finite(aux, 'raw geometry auxiliary raster')
        alpha=aux[1].clamp(0,1)
        depth=torch.where(alpha>.001,aux[0]/alpha.clamp_min(.001)*maximum,torch.zeros_like(alpha))
        require_finite(depth, 'expected depth')
        require_finite(alpha, 'alpha')
    return rgb.permute(1,2,0).cpu().numpy(),depth.cpu().numpy(),alpha.cpu().numpy()


def active_targets(folder, cfg, gaussians, init, names, dest):
    """Select round-three views from current Gaussian coverage, training cameras only."""
    import numpy as np
    from PIL import Image
    from part3.protocol import interpolate_cameras

    prior=[]
    for r in (1,2):
        prior.extend(read(folder/f'generation/round{r}/observations.json'))
    old_poses=[np.asarray(x['w2c'],dtype=np.float64) for x in prior]
    w2cs=np.asarray(init['w2c'],dtype=np.float64)
    centers=np.linalg.inv(w2cs)[:,:3,3]
    gaps=np.linalg.norm(np.diff(centers,axis=0),axis=1)
    positive=gaps[gaps>1e-10]
    norm=float(np.median(positive)) if len(positive) else 1.
    source_dir=folder/'sparse_inputs/images'
    candidates=[]
    for i in range(len(names)-1):
        for t in (.25,.5,.75):
            K,w2c=interpolate_cameras(init['intrinsics'][i],init['intrinsics'][i+1],
                                      init['w2c'][i],init['w2c'][i+1],t)
            if any(np.max(np.abs(w2c-p))<1e-5 for p in old_poses):
                continue
            name=f'a3_interval{i:03d}_t{int(t*100):02d}'
            with Image.open(source_dir/names[i]) as im:
                ow,oh=im.size
            scale=min(1.,cfg['generated_long_edge']/max(ow,oh))
            width=max(8,int(round(ow*scale/8))*8);height=max(8,int(round(oh*scale/8))*8)
            # Match the first-reference intrinsics actually used by generation.
            K=resize_intrinsics(init['intrinsics'][i],(ow,oh),(width,height))
            c=camera(name,K,w2c,width,height)
            _,_,alpha=render_geometry(gaussians,c)
            coverage=float((alpha>=cfg['consistency']['min_alpha']).mean())
            center=np.linalg.inv(w2c)[:3,3]
            nearest=float(np.linalg.norm(centers-center,axis=1).min()/norm)
            novelty=min(nearest,1.)
            uncertainty=1.-abs(2.*coverage-1.)
            score=.7*uncertainty+.3*novelty
            candidates.append({'id':name,'round':3,'interval_index':i,
                'source_names':[names[i],names[i+1]],'t':t,'K':K.tolist(),'w2c':w2c.tolist(),
                'width':width,'height':height,'active_score':score,
                'predicted_alpha_coverage':coverage,'coverage_uncertainty':uncertainty,
                'camera_novelty':novelty,'training_only':True})
    if not candidates:
        raise RuntimeError('Active planner produced no novel training-camera candidates')
    ranked=sorted(candidates,key=lambda x:(-x['active_score'],x['interval_index'],x['t']))
    selected=[];used_intervals=set()
    for item in ranked:
        if item['interval_index'] in used_intervals:
            continue
        selected.append(item);used_intervals.add(item['interval_index'])
        if len(selected)>=cfg['targets_per_round']:
            break
    # Prefer one view per interval, then fill the remaining budget from
    # other novel candidates if too few distinct intervals are available.
    if len(selected)<cfg['targets_per_round']:
        for item in ranked:
            if item not in selected:
                selected.append(item)
                if len(selected)>=cfg['targets_per_round']:break
    write(dest/'active_plan.json',{'schema':1,'planner':'round3_current_model_alpha_uncertainty_plus_camera_novelty',
        'scores':ranked,'selected_ids':[x['id'] for x in selected],
        'target_budget_requested':cfg['targets_per_round'],'target_budget_actual':len(selected),
        'candidate_count':len(candidates),
        'source_camera_names':names,'prior_generated_ids':[x['id'] for x in prior],
        'test_images_or_poses_read':False,'current_model_checkpoint_sha256':sha(branch_path(folder,'generated2'))})
    return selected


def tensor_image(rgb):
    import numpy as np
    from PIL import Image
    require_finite(rgb, 'RGB before PNG quantization')
    return Image.fromarray((np.clip(rgb,0,1)*255).round().astype(np.uint8),'RGB')


def generation(folder,cfg,round_index):
    import numpy as np
    import torch
    from PIL import Image
    from scipy.ndimage import map_coordinates
    from part3.protocol import select_intervals,geometry_consistency
    from part3.geoquery_adapter import FrozenGeoQuery
    previous=branch_path(folder,'initial' if round_index==1 else f'generated{round_index-1}')
    gaussians,_,_,_=model(folder,cfg,previous)
    dest=folder/f'generation/round{round_index}'
    dest.mkdir(parents=True,exist_ok=False)
    init=np.load(folder/'initialization/imported_sparse_cameras.npz',allow_pickle=False)
    names=init['names'].tolist()
    if round_index==3:
        targets=active_targets(folder,cfg,gaussians,init,names,dest)
    else:
        targets=select_intervals(names,init['intrinsics'],init['w2c'],round_index,cfg['targets_per_round'])
    prepared=[]
    # Materialize only training-derived inputs before loading the diffusion model.
    for target in targets:
        i=names.index(target['source_names'][0])
        with Image.open(folder/'sparse_inputs/images'/names[i]) as im:
            original=im.copy()
        ow,oh=original.size
        scale=min(1.,cfg['generated_long_edge']/max(ow,oh))
        width=max(8,int(round(ow*scale/8))*8)
        height=max(8,int(round(oh*scale/8))*8)
        K=resize_intrinsics(init['intrinsics'][i],(ow,oh),(width,height))
        target.update(K=K.tolist(),width=width,height=height,
                      intrinsic_policy='Use real reference K scaled with PIL pixel centers; shared target/ref K')
        c=camera(target['id'],K,target['w2c'],width,height)
        rgb,depth,alpha=render_geometry(gaussians,c)
        reference=original.resize((width,height),Image.Resampling.BILINEAR)
        ref_camera=camera(names[i],K,init['w2c'][i],width,height)
        _,ref_depth,ref_alpha=render_geometry(gaussians,ref_camera)
        ref_depth=np.where(ref_alpha>=cfg['consistency']['min_alpha'],ref_depth,0).astype(np.float32)
        sub=dest/target['id'];sub.mkdir()
        tensor_image(rgb).save(sub/'render_before.png')
        reference.save(sub/'real_reference.png')
        np.savez_compressed(sub/'geometry.npz',render_depth=depth,render_alpha=alpha,reference_depth=ref_depth)
        prepared.append((target,reference,ref_depth,depth,alpha,init['w2c'][i].copy()))
    del gaussians
    torch.cuda.empty_cache()
    refiner=FrozenGeoQuery(ROOT/'backends/geoquery',ROOT/'weights/part3/sd-turbo',
        ROOT/'weights/part3/GeoQuery/geoquery_window_size3_down1.pkl',
        expected_checkpoint_sha256='3ac78edb35ba267a19855b4041c8c07eef44f4c8df1cc5bd486843f86ae17ce1')
    observations=[]
    for target,reference,ref_depth,depth,alpha,ref_pose in prepared:
        sub=dest/target['id']
        before=Image.open(sub/'render_before.png').convert('RGB')
        restored,details=refiner.restore(before,reference,ref_depth,np.asarray(target['K']),ref_pose,
                                        np.asarray(target['w2c']),seed=cfg['seed']+round_index)
        restored.save(sub/'generated.png')
        weights,gate=geometry_consistency(np.asarray(reference),ref_depth,np.asarray(target['K']),ref_pose,
            np.asarray(restored),depth,np.asarray(target['K']),np.asarray(target['w2c']),alpha,**cfg['consistency'])
        np.save(sub/'weights.npy',weights)
        Image.fromarray((weights*255).round().astype(np.uint8)).save(sub/'consistency.png')
        accepted=gate['accepted_fraction']>=cfg['minimum_accepted_pixel_fraction']
        item={**target,'accepted':accepted,'gate':gate,'diffusion':details,
              'image':str((sub/'generated.png').relative_to(folder)),
              'weights':str((sub/'weights.npy').relative_to(folder)),
              'source_checkpoint_sha256':sha(previous),
              'generated_sha256':sha(sub/'generated.png'),'weights_sha256':sha(sub/'weights.npy')}
        observations.append(item)
        print(json.dumps({'event':'generated','scene':folder.name,'round':round_index,
                          'view':target['id'],'accepted':accepted,'gate':gate}),flush=True)
    write(dest/'observations.json',observations)
    if not any(o['accepted'] for o in observations):
        raise RuntimeError('All generated views failed consistency; no silent baseline substitution')


def evaluate(folder,cfg,stage):
    import numpy as np
    import torch
    import lpips
    from PIL import Image
    from gaussian_renderer import render
    from utils.loss_utils import ssim
    from part1.geometry import read_model, camera_centers, fit_sim3,transform_model,quaternion_to_matrix
    protocol=read(folder/'protocol.json')
    for name,digest in protocol['reference_sha256'].items():
        if sha(Path(protocol['reference_dir'])/name)!=digest:
            raise ValueError('Frozen evaluation reference changed')
    reference=read_model(protocol['reference_dir'])
    with np.load(folder/'initialization/imported_sparse_cameras.npz',allow_pickle=False) as a:
        names=a['names'].tolist()
        predicted=np.linalg.inv(a['w2c'])[:,:3,3]
    ref_centers=camera_centers(reference)
    scale,rotation,translation=fit_sim3(np.asarray([ref_centers[n] for n in names]),predicted)
    aligned=transform_model(reference,scale,rotation,translation)
    by_name={x['name']:x for x in aligned['images'].values()}
    mapping=[]
    for name in protocol['test']:
        im=by_name[name];intr=aligned['cameras'][im['camera_id']]
        if intr['model']=='PINHOLE': fx,fy,cx,cy=intr['params']
        elif intr['model']=='SIMPLE_PINHOLE':
            fx,cx,cy=intr['params'];fy=fx
        else: raise ValueError('Evaluation reference is not undistorted pinhole')
        w2c=np.eye(4);w2c[:3,:3]=quaternion_to_matrix(im['qvec']);w2c[:3,3]=im['tvec']
        mapping.append({'name':name,'K':[[fx,0,cx],[0,fy,cy],[0,0,1]],'w2c':w2c.tolist(),
                        'width':intr['width'],'height':intr['height']})
    frozen={'fit_names':names,'scale':scale,'rotation':rotation.tolist(),'translation':translation.tolist(),'test':mapping}
    frozen_path=folder/'evaluation_cameras.json'
    if frozen_path.exists():
        if read(frozen_path)!=frozen:raise ValueError('Evaluation camera transform changed')
    else:write(frozen_path,frozen)
    gaussians,_,iteration,_=model(folder,cfg,branch_path(folder,stage))
    cache=Path(os.environ['TORCH_HOME'])/'hub/checkpoints'
    if sha(cache/'vgg16-397923af.pth')!='397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0':
        raise ValueError('VGG16 V1 SHA differs')
    if sha(cache/'vgg.pth')!='a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868':
        raise ValueError('LPIPS calibration SHA differs')
    net=lpips.LPIPS(net='vgg',version='0.1',model_path=str(cache/'vgg.pth'),verbose=False).float().eval().cuda()
    dest=folder/f'evaluation/{stage}/test/ours_{iteration}'
    if dest.exists():raise FileExistsError(dest)
    (dest/'renders').mkdir(parents=True);(dest/'gt').mkdir()
    values=[];bg=torch.zeros(3,device='cuda')
    with torch.no_grad(),torch.autocast('cuda',enabled=False):
        for ordinal,item in enumerate(mapping):
            name=item['name'];path=Path(protocol['image_dir'])/name
            if sha(path)!=protocol['sha256'][name]:raise ValueError('Test RGB changed')
            with Image.open(path) as img: gt_pil=img.copy()
            if gt_pil.mode!='RGB' or gt_pil.size!=(item['width'],item['height']):
                raise ValueError('Full original test image dimensions/mode differ')
            c=camera(name,item['K'],item['w2c'],*gt_pil.size)
            predicted=render(c,gaussians,pipe(),bg,separate_sh=False)['render'].float()
            require_finite(predicted, 'raw heldout render')
            predicted=predicted.clamp(0,1)
            # Measure exactly the archived RGB8 PNGs, as in corrected Part 1.
            tensor_image(predicted.permute(1,2,0).cpu().numpy()).save(dest/'renders'/f'{ordinal:05d}.png')
            gt_pil.save(dest/'gt'/f'{ordinal:05d}.png')
            with Image.open(dest/'renders'/f'{ordinal:05d}.png') as png:
                pred=torch.from_numpy(np.array(png).copy()).permute(2,0,1).cuda().float()/255
            gt=torch.from_numpy(np.array(gt_pil).copy()).permute(2,0,1).cuda().float()/255
            mse=(pred-gt).square().mean()
            row={'name':name,'ordinal':ordinal,'PSNR':float(-10*torch.log10(mse)),
                 'SSIM':float(ssim(pred,gt)),'LPIPS':float(net((2*pred-1)[None],(2*gt-1)[None],normalize=False).mean())}
            if not all(math.isfinite(row[k]) for k in ['PSNR','SSIM','LPIPS']):raise FloatingPointError(row)
            values.append(row)
    means={k:float(torch.tensor([r[k] for r in values],dtype=torch.float32).mean()) for k in ['PSNR','SSIM','LPIPS']}
    write(dest.parent.parent/'metrics.json',{'scene':folder.name,'stage':stage,'iteration':iteration,'count':len(values),
          **means,'per_image':values,'camera_mapping_sha256':sha(frozen_path),
          'protocol_sha256':sha(folder/'protocol.json'),'config_sha256':sha(EXPERIMENT/'config.json'),
          'model_sha256':sha(branch_path(folder,stage)),'metric_protocol':cfg['metrics']})
    print(json.dumps({'event':'metrics','scene':folder.name,'stage':stage,**means}),flush=True)


def main():
    global EXPERIMENT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-root', required=True, type=Path, help='Separate copied experiment; historical v1 is read-only')
    parser.add_argument('--phase',required=True,choices=['prepare','initialize','train','generate','evaluate'])
    parser.add_argument('--scene',choices=config()['scenes'])
    parser.add_argument('--stage',choices=['initial','generated1','generated2','generated3','control1','control2','control3'])
    parser.add_argument('--round',type=int,choices=[1,2,3])
    parser.add_argument('--backup-receipt',required=True,type=Path)
    parser.add_argument('--phase-id',required=True)
    args=parser.parse_args()
    historical=EXPERIMENT.resolve()
    EXPERIMENT=args.experiment_root.resolve()
    if EXPERIMENT == historical or historical in EXPERIMENT.parents or not EXPERIMENT.is_relative_to(ROOT/'experiments'):
        parser.error('Use a separate experiment under ROOT/experiments; historical v1 is read-only')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,150}',args.phase_id):
        parser.error('phase-id must be a safe single path component')
    if args.phase in ['train','evaluate'] and not args.stage:
        parser.error('train/evaluate requires --stage')
    if args.phase=='generate' and args.round is None:
        parser.error('generate requires --round')
    receipt=read(args.backup_receipt)
    if receipt.get('snapshot_status')!='snapshot_complete' or not receipt.get('crc_verified') or not receipt.get('snapshot_sha256'):
        raise ValueError('A verified local pre-run source/Git backup is required')
    if receipt.get('phase_id')!=args.phase_id:
        raise ValueError('Backup receipt is not bound to this phase')
    for name,digest in receipt.get('source_sha256',{}).items():
        source=ROOT/name
        if not source.resolve().is_relative_to(ROOT) or sha(source)!=digest:
            raise ValueError('Deployed source differs from local pre-run snapshot: '+name)
    if args.phase!='prepare' and not args.scene:
        parser.error('A phase requires --scene')
    state=EXPERIMENT/'phases'/args.phase_id
    state.mkdir(parents=True,exist_ok=False)
    write(state/'state.json',{'status':'running','phase':args.phase,'scene':args.scene,
                             'stage':args.stage,'round':args.round,'pid':os.getpid(),'started_utc':now(),
                             'backup_receipt':receipt})
    started=time.perf_counter()
    try:
        cfg=config()
        if args.phase=='prepare':prepare(args)
        else:
            if cfg!=read(EXPERIMENT/'config.json'):raise ValueError('Frozen configuration differs')
            required_gib=(24 if args.phase=='generate' else 4 if args.phase=='initialize'
                          or args.scene!='Waymo-405841' else 12)
            gpu_guard(required_gib,100 if args.phase=='initialize' else 60)
            setup_cuda(cfg['seed'])
            folder=EXPERIMENT/args.scene
            if args.phase=='initialize':initialize(folder,cfg)
            elif args.phase=='train':train(folder,cfg,args.stage)
            elif args.phase=='generate':generation(folder,cfg,args.round)
            elif args.phase=='evaluate':evaluate(folder,cfg,args.stage)
        status={'status':'complete','completed_utc':now(),'elapsed_seconds':time.perf_counter()-started}
    except BaseException as exc:
        status={'status':'failed','error_type':type(exc).__name__,'error':str(exc),
                'completed_utc':now(),'elapsed_seconds':time.perf_counter()-started}
        write(state/'completion.json',status)
        raise
    write(state/'completion.json',status)
    print(json.dumps({'event':'phase_complete','phase_id':args.phase_id,**status}),flush=True)


if __name__=='__main__':
    main()
