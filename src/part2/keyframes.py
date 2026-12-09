"""Training-only keyframe quality and connected temporal selection ablation."""
import argparse,csv,hashlib,json
from pathlib import Path
import cv2
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--plan-only',action='store_true',help='Score/select without staging symlinks (e.g. local Windows audit)')
    a=p.parse_args();pr=json.loads(a.protocol.read_text());out=a.output;out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
    names=pr['full'];assert len(names)==244 and len(pr['test'])==35 and not set(names)&set(pr['test'])
    orb=cv2.ORB_create(nfeatures=2000,fastThreshold=10);rows=[];desc={};coords={};images=Path(pr['image_dir'])
    for n in names:
        path=images/n;assert hashlib.sha256(path.read_bytes()).hexdigest()==pr['sha256'][n]
        rgb=cv2.imread(str(path));assert rgb is not None
        gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY);kp,d=orb.detectAndCompute(gray,None);h,w=gray.shape
        xy=np.array([k.pt for k in kp],dtype=np.float32).reshape(-1,2)
        cells={(min(5,int(x/w*6)),min(5,int(y/h*6))) for x,y in xy}
        rows.append({'name':n,'sharpness':float(cv2.Laplacian(gray,cv2.CV_32F).var()),'feature_count':len(kp),
            'feature_coverage':len(cells)/36,'dark_fraction':float((gray<12).mean()),'clipped_fraction':float((gray>245).mean()),
            'mean_luminance':float(gray.mean()/255)})
        desc[n]=d;coords[n]=xy
    def percentile(key):
        # Equal feature counts/coverage must not receive a chronological tie bias.
        v=np.array([r[key] for r in rows]);order=np.argsort(v,kind='stable');rank=np.empty(len(v))
        begin=0
        while begin<len(v):
            end=begin+1
            while end<len(v) and v[order[end]]==v[order[begin]]:end+=1
            rank[order[begin:end]]=(begin+end)/2/len(v)
            begin=end
        return rank
    q=.35*percentile('sharpness')+.25*percentile('feature_coverage')+.20*percentile('feature_count')
    for i,r in enumerate(rows):r['quality']=float(q[i]+.20*(1-r['dark_fraction']-r['clipped_fraction']))
    bins=np.array_split(np.arange(len(rows)),10)
    choices=[]
    for indices in bins:
        pool=sorted(indices,key=lambda i:-rows[i]['quality'])[:5]
        pool+= [i for i in indices if rows[i]['name'] in pr['sparse'] and i not in pool]
        choices.append([rows[i] for i in pool])
    edges={}
    def edge(n,m):
        if (n,m) in edges:return edges[n,m]['score']
        if desc[n] is None or desc[m] is None:return -2.
        matches=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc[n],desc[m],k=2)
        good=[x for pair in matches if len(pair)==2 for x,y in [pair] if x.distance<.75*y.distance]
        count=0;ratio=0.;median=0.
        if len(good)>=8:
            x=np.array([coords[n][g.queryIdx] for g in good]);y=np.array([coords[m][g.trainIdx] for g in good])
            cv2.setRNGSeed(0);_,mask=cv2.findFundamentalMat(x,y,cv2.FM_RANSAC,1.5,.99)
            if mask is not None:
                keep=mask.ravel().astype(bool);count=int(keep.sum());ratio=count/len(good)
                if count:median=float(np.median(np.linalg.norm(x[keep]-y[keep],axis=1)))
        score=.5*min(count/100,1)+.5*ratio-(.75 if count<20 else 0)
        if abs(int(Path(n).stem)-int(Path(m).stem))<10 or median<1.0 or count<20:score=-1e6
        edges[n,m]={'from':n,'to':m,'ratio_matches':len(good),'inliers':count,'inlier_ratio':ratio,'median_displacement_px':median,'score':score}
        return score
    scores=np.array([r['quality'] for r in choices[0]]);paths=[[r['name']] for r in choices[0]]
    for prev,current in zip(choices,choices[1:]):
        ns=[];npth=[]
        for r in current:
            vals=[scores[i]+r['quality']+.35*edge(v['name'],r['name']) for i,v in enumerate(prev)]
            i=int(np.argmax(vals));ns.append(vals[i]);npth.append(paths[i]+[r['name']])
        scores=np.array(ns);paths=npth
    selected=paths[int(np.argmax(scores))]
    assert scores.max()>-1e4,'No connected, nonredundant path; do not train failed selection'
    assert len(selected)==10 and len(set(selected))==10 and set(selected)<=set(names)
    if not a.plan_only:
        for variant,inputs in [('uniform',pr['sparse']),('quality',selected)]:
            folder=out/variant/'input/images';folder.mkdir(parents=True)
            for n in inputs:(folder/n).symlink_to((images/n).resolve())
    selected_edges=[edges[x,y] for x,y in zip(selected,selected[1:])]
    report={'scene':'Re10k-1','budget':10,'screened_training_frames':244,'test_frames':35,'test_RGB_or_poses_used':False,
        'feature_backend':{'opencv':cv2.__version__,'numpy':np.__version__,'threads':cv2.getNumThreads(),'opencl':cv2.ocl.useOpenCL()},
        'uniform':pr['sparse'],'quality':selected,'frame_metrics':rows,'selected_edges':selected_edges,'candidate_edges':list(edges.values()),
        'policy':'one per chronological training bin; top5 quality plus uniform candidate; DP with ORB/F-RANSAC connectivity; minimum10 timeline frames and1px median inlier displacement; no brightness adjustment',
        'sampling_caveat':'Uses 244 training frames for screening; reconstruction uses only selected10. This changes fixed-stride input identities and is a separate selection ablation.'}
    (out/'selection.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'uniform':pr['sparse'],'selected':selected,'minimum_edge_inliers':min(e['inliers'] for e in selected_edges)}),flush=True)

if __name__=='__main__':main()
