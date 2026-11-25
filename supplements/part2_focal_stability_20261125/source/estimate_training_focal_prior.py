"""Estimate one frozen focal prior from the ten reconstruction RGBs only, on CPU."""
import argparse,hashlib,json,math,os,resource,sys,time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--experiment',type=Path,required=True);a=ap.parse_args()
    root=a.experiment;spec=read(root/'spec.json');pr=read(root/'source_protocol.json');selection=read(root/'selection.json')
    names=selection['uniform'];assert len(set(names))==10 and set(names)<=set(pr['full']) and not set(names)&set(pr['test'])
    assert not (root/'focal_prior.json').exists(),'A frozen prior cannot be replaced'
    for rel,h in spec['da3_sha256'].items():assert sha(Path(spec['da3_model_dir'])/rel)==h
    for p,h in spec['focal_dependency_sha256'].items():assert sha(p)==h,'Prior implementation changed'
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from depth_anything_3.api import DepthAnything3
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(0);np.random.seed(0)
    assert not torch.cuda.is_available()
    images=[];source=[]
    for name in names:
        p=Path(pr['image_dir'])/name;assert sha(p)==pr['sha256'][name]
        with Image.open(p) as im:
            assert im.mode=='RGB' and im.size==(256,256)
            images.append(torch.from_numpy(np.array(im).copy()).permute(2,0,1).float()/255)
        source.append({'name':name,'sha256':sha(p)})
    x=torch.stack(images);_,_,h,w=x.shape
    # The native wrapper's process_res504/patch14 and normalization, on CPU.
    def nearest(n):
        down=n//14*14;up=down+14;return up if abs(up-n)<=abs(n-down) else down
    scale=504/max(h,w);nh=max(1,nearest(round(h*scale)));nw=max(1,nearest(round(w*scale)))
    x=F.interpolate(x,size=(nh,nw),mode='bicubic',align_corners=False)
    x=(x-torch.tensor([.485,.456,.406]).view(1,3,1,1))/torch.tensor([.229,.224,.225]).view(1,3,1,1)
    began=time.monotonic()
    model=DepthAnything3.from_pretrained(spec['da3_model_dir'],local_files_only=True).cpu().float().eval()
    assert all(p.dtype==torch.float32 for p in model.parameters() if p.is_floating_point())
    # API.forward enables autocast internally; call its unchanged underlying model
    # to keep the additional prior inference CPU float32, without altering native training.
    matrices=[];pairs=[]
    # Five fixed adjacent pairs bound CPU attention memory on the shared server.
    # Every reconstruction RGB is used exactly once; no data-driven pair selection.
    with torch.inference_mode(),torch.autocast('cpu',enabled=False):
        for start in range(0,10,2):
            raw=model.model(x[start:start+2][None],None,None,[],False,False,'saddle_balanced')
            k=raw['intrinsics'].detach().float().cpu().numpy();assert k.shape==(1,2,3,3)
            matrices.append(k);pairs.append(names[start:start+2]);del raw
            print(json.dumps({'event':'prior_pair_complete','pair':pairs[-1]}),flush=True)
    K=np.concatenate(matrices,axis=1);assert K.shape==(1,10,3,3) and np.isfinite(K).all()
    rows=[]
    for i,name in enumerate(names):
        fx=float(K[0,i,0,0])*w/nw;fy=float(K[0,i,1,1])*h/nh
        assert fx>0 and fy>0
        rows.append({'name':name,'fx_native_px':fx,'fy_native_px':fy,'mean_f_native_px':(fx+fy)/2})
    f=float(np.median([r['mean_f_native_px'] for r in rows]));assert math.isfinite(f) and f>0
    result={'status':'complete','focal_px':f,'statistic':'median over ten per-image (fx+fy)/2, scaled back to256 RGB pixels',
        'source_images':source,'per_image':rows,'raw_intrinsics_processed':K.tolist(),
        'only_training_RGB_used':True,'provided_intrinsics_or_poses_used':False,'test_used_for_selection':False,
        'device':'cpu','precision':'float32; API autocast bypassed through unchanged underlying model.forward',
        'input_shape':list(x.shape),'fixed_adjacent_pairs':pairs,'reference_view_strategy':'saddle_balanced','seed':0,
        'extra_cost':'Five two-view CPU training RGB prior forwards, shared by init-only/locked and all three seeds; not free baseline compute',
        'elapsed_seconds_nonbenchmark':time.monotonic()-began,'peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'implementation_sha256':sha(__file__),'focal_dependency_sha256':spec['focal_dependency_sha256'],'weights_sha256':spec['da3_sha256']}
    p=root/'focal_prior.json';tmp=p.with_suffix('.json.partial');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(p)
    print(json.dumps({'event':'training_focal_prior_frozen','focal_px':f,'images':10,'peak_rss_bytes':result['peak_process_rss_bytes']}),flush=True)
if __name__=='__main__':main()
