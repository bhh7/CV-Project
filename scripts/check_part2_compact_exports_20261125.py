"""CPU check of compact Adam arrays against independently saved native PLYs."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch

EXP=Path('/var/tmp/qliu608/cv_final/experiments/part2_quality_20261125_v6')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--variants',nargs='+',choices=['uniform','quality'],default=['uniform','quality'])
    parser.add_argument('--experiment',type=Path,default=EXP);args=parser.parse_args()
    records=[]
    for variant in args.variants:
        models=[args.experiment/variant/'model',args.experiment/variant/'model/refine_000300',args.experiment/variant/'model/refine_001000']
        cameras=[]
        for path in models:
            ckpt=path/'gaussian_adam_state.pth';ply=path/'hierarchy.ply';before={p.name:sha(p) for p in [ckpt,ply]}
            state=torch.load(ckpt,map_location='cpu',weights_only=False);n=state['active_gaussian_count'];params=state['gaussian_adam']['params']
            assert 0<n<state['reserved_capacity'];cameras.append(state['camera_hash'])
            checked=0
            for key,param in params.items():
                for name in ['val','exp_avg','exp_avg_sq']:
                    t=param[name];assert t.shape[0]==n and torch.isfinite(t).all()
                    if name=='exp_avg_sq':assert (t>=0).all()
                    checked+=1
            with ply.open('rb') as f:
                assert f.readline()==b'ply\n' and f.readline()==b'format binary_little_endian 1.0\n'
                fields=[];count=None
                while True:
                    line=f.readline().decode().strip()
                    assert line,'Truncated PLY header'
                    if line=='end_header':break
                    parts=line.split()
                    if parts[:2]==['element','vertex']:count=int(parts[2])
                    if parts[0]=='property':
                        dtype={'float':'<f4','int32':'<i4'}[parts[1]];fields.append((parts[2],dtype))
                assert count==n
                vertices=np.fromfile(f,dtype=np.dtype(fields),count=n)
            assert len(vertices)==n
            mapping={'xyz':['x','y','z'],'f_dc':['f_dc_0','f_dc_1','f_dc_2'],
                     'opacity':['opacity'],'scaling':['scale_0','scale_1','scale_2'],'rotation':['rot_0','rot_1','rot_2','rot_3']}
            for key,fields in mapping.items():
                exported=np.column_stack([vertices[f] for f in fields]).astype(np.float32)
                saved=params[key]['val'].numpy().reshape(n,-1)
                assert exported.tobytes()==saved.tobytes(),key+' differs between PLY and Adam archive'
            assert before=={p.name:sha(p) for p in [ckpt,ply]}
            records.append({'variant':variant,'path':str(path),'additional_steps':state['additional_steps'],
                'active_gaussians':n,'reserved_capacity_not_archived':state['reserved_capacity'],
                'finite_adam_parameter_arrays':checked,'bitwise_PLY_parameter_groups':list(mapping),
                'checkpoint_bytes':ckpt.stat().st_size,'read_only_hashes':before})
        assert len(set(cameras))==1,'Cameras changed across fixed-pose refinement stages'
    print(json.dumps({'status':'passed','records':records,'scope':'CPU active-state and native export checks; full CUDA training resume not tested'}))
if __name__=='__main__':main()
