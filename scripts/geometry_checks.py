"""Pinhole rectification and reference-only visibility; no evaluation RGB."""
import numpy as np
import cv2


def rectify(array, source_K, target_K, size, nearest=False):
    w, h = size
    yy, xx = np.mgrid[:h, :w]
    ray = np.stack([xx, yy, np.ones_like(xx)], -1) @ np.linalg.inv(target_K).T
    uv = ray @ np.asarray(source_K).T
    u, v = (uv[..., 0] / uv[..., 2]).astype('float32'), (uv[..., 1] / uv[..., 2]).astype('float32')
    valid = (u >= 0) & (v >= 0) & (u <= array.shape[1]-1) & (v <= array.shape[0]-1)
    out = cv2.remap(np.asarray(array), u, v, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out[~valid] = 0
    return out, valid


def project_reference(rgb, depth, K, source_pose, target_pose):
    """Bilinear forward splat, target-camera Z-buffer, 1% depth-layer tolerance."""
    h, w = depth.shape
    yy, xx = np.mgrid[:h, :w]
    ray = np.stack([xx, yy, np.ones_like(xx)], -1) @ np.linalg.inv(K).T
    xyz = ray * depth[..., None]
    world = (xyz-source_pose[:3, 3]) @ source_pose[:3, :3]
    xyz_t = world @ target_pose[:3, :3].T + target_pose[:3, 3]
    uv = xyz_t @ K.T
    z = xyz_t[..., 2]
    den = np.where(z > 1e-8, z, 1.)
    u, v = uv[..., 0]/den, uv[..., 1]/den
    valid = (depth > 0) & np.isfinite(depth) & np.isfinite(u) & np.isfinite(v) & (z > 1e-8)
    valid &= (u > -1) & (v > -1) & (u < w) & (v < h)
    u, v, z, color = u[valid], v[valid], z[valid], rgb[valid]
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    entries = []
    for dx, dy in [(0,0),(1,0),(0,1),(1,1)]:
        x, y = x0+dx, y0+dy
        wt = (1-np.abs(u-x))*(1-np.abs(v-y))
        ok = (x >= 0)&(x < w)&(y >= 0)&(y < h)&(wt > 1e-6)
        entries.append((y[ok]*w+x[ok], wt[ok], z[ok], color[ok]))
    nearest = np.full(h*w, np.inf)
    for idx, wt, dep, col in entries: np.minimum.at(nearest, idx, dep)
    total, dz, colors = np.zeros(h*w), np.zeros(h*w), np.zeros((h*w,3))
    for idx, wt, dep, col in entries:
        ok = dep <= nearest[idx]*1.01
        idx, wt, dep, col = idx[ok], wt[ok], dep[ok], col[ok]
        np.add.at(total,idx,wt);np.add.at(dz,idx,wt*dep)
        np.add.at(colors,idx,wt[:,None]*col)
    out = colors/np.maximum(total[:,None],1e-12)
    dep = dz/np.maximum(total,1e-12)
    return out.reshape(h,w,3).astype('float32'),dep.reshape(h,w).astype('float32'),(total>1e-5).reshape(h,w)


def reference_support(warps, depths, masks):
    """Discard occluded farther evidence; mark two-reference depth agreement."""
    z = np.stack(depths); valid = np.stack(masks)
    near = np.min(np.where(valid,z,np.inf),axis=0)
    valid &= z <= near[None]*1.1
    weight = valid.astype('float32')
    weight /= np.maximum(weight.sum(0),1)[None]
    return weight,valid.sum(0),np.sum(weight[...,None]*np.stack(warps),axis=0)


def fuse(before, candidates, weights):
    return np.clip(before+np.sum(weights[...,None]*(np.stack(candidates)-before[None]),axis=0),0,1)


def test_geometry():
    h,w=12,16;K=np.array([[20.,0,7.5],[0,20.,5.5],[0,0,1.]])
    pose=np.eye(4);rgb=np.random.default_rng(1).random((h,w,3)).astype('float32');depth=np.full((h,w),2.,'float32')
    r,valid=rectify(rgb,K,K,(w,h));assert valid.all() and np.allclose(r,rgb,atol=1e-6)
    r,z,m=project_reference(rgb,depth,K,pose,pose)
    assert m.all() and np.allclose(r,rgb,atol=1e-6) and np.allclose(z,depth)
    target=pose.copy();target[0,3]=-.1
    r,z,m=project_reference(rgb,depth,K,pose,target)
    assert np.allclose(r[:,:-1],rgb[:,1:],atol=1e-6) and not m[:,-1].any()
    wt,n,warped=reference_support([rgb,rgb*0],[depth,depth*2],[np.ones_like(depth,bool)]*2)
    assert (wt[0]==1).all() and (wt[1]==0).all() and np.allclose(warped,rgb)
    assert np.allclose(fuse(rgb,[rgb*0,rgb*0],np.zeros((2,h,w))),rgb)
    print('GEOMETRY_TESTS_OK identity, translated-camera shift, occlusion, no-support fallback')


if __name__=='__main__':test_geometry()
