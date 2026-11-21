"""Estimate reference depth from frozen sparse RGB and estimated cameras only."""
from pathlib import Path
import argparse,hashlib,json,os,sys
import numpy as np
import torch
ROOT=Path(os.environ.get('CV_PROJECT_ROOT', Path(__file__).resolve().parents[1]))
EXP=ROOT/'experiments/part3_reference_diagnostic_20261121_v2'
WEIGHTS=Path(os.environ['DA3_MODEL_DIR'])
sys.path.insert(0,str(ROOT/'scripts'))
from run_part3_server_checked_20261119 import gpu_guard,sha,read,write

def main(scene):
    from depth_anything_3.api import DepthAnything3
    p=read(EXP/scene/'plan.json');a=np.load(EXP/scene/'sparse_cameras.npz',allow_pickle=False)
    names=a['names'].tolist();assert names==p['sparse_names']
    files=[str(Path(p['image_dir'])/n) for n in names]
    for n,f in zip(names,files):assert sha(f)==p['rgb_sha256'][n]
    gpu_guard(18,60);torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.45)
    model=DepthAnything3.from_pretrained(str(WEIGHTS),local_files_only=True).to('cuda').eval()
    trace={};original=model._align_to_input_extrinsics_intrinsics
    def alignment(ex,intr,pred,align):
        trace['raw_predicted_extrinsics']=pred.extrinsics.copy()
        trace['raw_depth_median']=float(np.median(pred.depth))
        result=original(ex,intr,pred,align)
        trace['aligned_depth_median']=float(np.median(result.depth))
        return result
    model._align_to_input_extrinsics_intrinsics=alignment
    pred=model.inference(files,extrinsics=a['w2c'].astype('float32'),intrinsics=a['intrinsics'].astype('float32'),
        align_to_input_ext_scale=True,process_res=504,process_res_method='upper_bound_resize',
        ref_view_strategy='first',export_dir=None)
    assert pred.depth.shape[0]==len(names) and np.isfinite(pred.depth).all() and (pred.depth>0).all()
    assert np.allclose(pred.extrinsics,a['w2c'][:,:3],atol=1e-5)
    np.savez_compressed(EXP/scene/'da3_depths.npz',names=np.asarray(names),depth=pred.depth.astype('float32'),
        intrinsics=pred.intrinsics.astype('float32'),extrinsics=pred.extrinsics.astype('float32'),
        confidence=pred.conf.astype('float32'),raw_extrinsics=trace.pop('raw_predicted_extrinsics'))
    write(EXP/scene/'da3_provenance.json',{'names':names,'input_count':len(names),'depth_shape':list(pred.depth.shape),
        'only_sparse_saved_keyframes':True,'input_poses':'Part2 estimated sparse cameras; no full/dev/test cameras',
        'alignment':'Official DA3 API alignment to supplied sparse camera scale',
        'conditioning_precision':'Official DA3 forward bf16 autocast; saved depth float32; TF32 disabled',
        'confidence_policy':'Archived raw DA3 confidence; not mislabelled as calibrated probability; no tuned confidence cutoff',
        'weights_sha256':sha(WEIGHTS/'model.safetensors'),'config_sha256':sha(WEIGHTS/'config.json'),
        'api_sha256':sha(sys.modules['depth_anything_3.api'].__file__),**trace})
    print('DA3_COMPLETE',scene,pred.depth.shape,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);main(ap.parse_args().scene)
