"""CPU-only check that every DA3 trainable parameter is covered by the pinned checkpoint."""
import contextlib,hashlib,io,json,os,sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
sys.dont_write_bytecode=True
sys.path.insert(0,'/data/disk2/home/rliu595/aiaa3201/code/i3dgs/submodules/Depth-Anything-3/src')
import torch
torch.set_num_threads(2)
from safetensors import safe_open
from depth_anything_3.api import DepthAnything3
DIR=Path('/data/disk2/home/qliu608/cv_final/runtime/part2_native_quality_20261125/models/DA3-BASE')
def main():
    before=hashlib.sha256((DIR/'model.safetensors').read_bytes()).hexdigest()
    assert before=='e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5'
    log=io.StringIO()
    with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        model=DepthAnything3.from_pretrained(str(DIR),local_files_only=True).eval()
    params=dict(model.named_parameters());missing=[];wrong=[]
    with safe_open(DIR/'model.safetensors',framework='pt',device='cpu') as f:
        keys=set(f.keys())
        for name,p in params.items():
            if name not in keys:missing.append(name)
            elif list(p.shape)!=f.get_slice(name).get_shape():wrong.append(name)
    assert all(p.device.type=='cpu' for p in params.values())
    after=hashlib.sha256((DIR/'model.safetensors').read_bytes()).hexdigest();assert before==after
    result={'status':'passed' if not missing and not wrong else 'needs_review','device':'CPU only, no forward/training',
        'trainable_parameter_names':len(params),'tensor_keys_in_checkpoint':len(keys),
        'missing_parameter_names':missing,'shape_mismatch_names':wrong,'checkpoint_sha256':before,
        'load_log':log.getvalue()[-4000:]}
    print(json.dumps(result))
if __name__=='__main__':main()
