"""Training-reference reprojection signals for view planning; no file access."""
from __future__ import annotations
import numpy as np


def reprojection_signals(rgb, depth, alpha, K, pose, ref_rgb, ref_depth, ref_K, ref_pose):
    """Measure reference support and photometric/depth disagreement, float64 geometry.

    Inputs are current reconstructed geometry and a real training reference.
    Depth disagreement alone is not trusted: a candidate must also have visible,
    depth-consistent support. Returned photo residual uses only that support.
    """
    rgb=np.asarray(rgb,dtype=np.float32);ref_rgb=np.asarray(ref_rgb,dtype=np.float32)
    depth=np.asarray(depth,dtype=np.float64);ref_depth=np.asarray(ref_depth,dtype=np.float64)
    alpha=np.asarray(alpha,dtype=np.float64)
    h,w=depth.shape;rh,rw=ref_depth.shape
    assert rgb.shape==(h,w,3) and ref_rgb.shape==(rh,rw,3) and alpha.shape==(h,w)
    assert np.isfinite(rgb).all() and np.isfinite(ref_rgb).all()
    yy,xx=np.mgrid[:h,:w]
    rays=np.stack([xx,yy,np.ones_like(xx)],axis=-1)@np.linalg.inv(K).T
    valid=np.isfinite(depth)&(depth>0)&np.isfinite(alpha)&(alpha>=.5)
    xyz=rays*np.where(valid,depth,0)[...,None]
    world=(xyz-pose[:3,3])@pose[:3,:3]
    projected=(world@ref_pose[:3,:3].T+ref_pose[:3,3])@ref_K.T
    z=projected[...,2]
    den=np.where(np.abs(z)>1e-12,z,1.)
    u,v=projected[...,0]/den,projected[...,1]/den
    inside=valid&(z>0)&np.isfinite(u)&np.isfinite(v)&(u>=0)&(u<=rw-1)&(v>=0)&(v<=rh-1)
    u=np.clip(np.nan_to_num(u),0,rw-1);v=np.clip(np.nan_to_num(v),0,rh-1)
    xn=np.floor(u+.5).astype(int);yn=np.floor(v+.5).astype(int)
    rd=ref_depth[yn,xn]
    overlap=inside&np.isfinite(rd)&(rd>0)
    error=np.abs(z-rd)/np.maximum(np.maximum(z,rd),1e-12)
    consistent=overlap&(error<=.1)
    x0=np.floor(u).astype(int);y0=np.floor(v).astype(int)
    x1=np.minimum(x0+1,rw-1);y1=np.minimum(y0+1,rh-1)
    dx=(u-x0)[...,None];dy=(v-y0)[...,None]
    warped=(1-dx)*(1-dy)*ref_rgb[y0,x0]+dx*(1-dy)*ref_rgb[y0,x1]+(1-dx)*dy*ref_rgb[y1,x0]+dx*dy*ref_rgb[y1,x1]
    photo=np.abs(rgb-warped).mean(axis=-1)
    return {'overlap_fraction':float(overlap.mean()),'supported_fraction':float(consistent.mean()),
        'photo_residual':float(np.minimum(photo[consistent]/.25,1).mean()) if consistent.any() else 0.,
        'depth_disagreement':float(np.minimum(error[overlap]/.1,1).mean()) if overlap.any() else 0.,
        'missing_alpha':float(1-valid.mean()),'support_pixels':int(consistent.sum())}


def candidate_score(signals, novelty):
    support=max(s['supported_fraction'] for s in signals)
    usable=[s for s in signals if s['supported_fraction']>=.05]
    if not usable:return None
    # Average both usable endpoints: do not select a view only because one is occluded.
    photo=float(np.mean([s['photo_residual'] for s in usable]))
    disagreement=float(np.mean([s['depth_disagreement'] for s in usable]))
    missing=float(np.mean([s['missing_alpha'] for s in usable]))
    score=float(np.sqrt(support)*(.55*photo+.25*disagreement+.15*missing+.05*novelty))
    return {'active_score':score,'supported_fraction':support,'photo_residual':photo,
        'depth_disagreement':disagreement,'missing_alpha':missing,'camera_novelty':float(novelty)}


def diverse_select(candidates, score_key, count):
    ranked=sorted(candidates,key=lambda c:(-c[score_key],c['interval_index'],c['t']))
    result=[];used=set()
    for c in ranked:
        if c['interval_index'] in used:continue
        result.append(c);used.add(c['interval_index'])
        if len(result)==count:break
    if len(result)!=count:raise ValueError('Insufficient supported training intervals for matched view count')
    return result
