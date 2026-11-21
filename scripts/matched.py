"""One DL3DV first-round run with archived warp RGB and exact gain masks."""
from pathlib import Path
import os, shutil, sys, json
import numpy as np

root = Path(os.environ.get('CV_PROJECT_ROOT', Path(__file__).resolve().parents[1]))
experiment = root / 'experiments/part3_matched_mask_20261121'
previous = experiment.parent / 'part3_feedback_20261121'

import feedback as f

scene = 'Dl3dv-2'
branch = 'warp_gain_mask'
f.EXP = experiment
base = previous / scene
new = experiment / scene / branch
read, write, sha = f.read, f.write, f.g.sha

def prepare():
    bindings = read(experiment/'inputs.json')
    for rel, digest in bindings.items():
        assert sha(previous/rel) == digest, rel
    config = read(previous/'config.json')
    config.update(experiment=experiment.name, feedback_branches=[branch],
                  supervision='Reuse exact warp RGB8 and gain binary weights on the same four round-one targets')
    write(experiment/'config.json', config)
    f.setup(scene, branch)
    obsfile = Path('generation/round1/observations.json')
    warp = read(base/'warp'/obsfile)
    gain = read(base/'gain'/obsfile)
    checkpoint = sha(new/'models/initial/checkpoint.pth')
    assert len(warp) == len(gain) == 4
    rows = []
    for w, v in zip(warp, gain):
        assert w['accepted'] and v['accepted']
        for key in ['id','K','w2c','width','height','before_sha256','source_names','source_checkpoint_sha256']:
            assert w[key] == v[key], key
        assert w['source_checkpoint_sha256'] == checkpoint
        image = base/'warp'/w['image']
        mask = base/'gain'/v['weights']
        fullmask = base/'warp'/w['weights']
        assert (sha(image),sha(mask),sha(fullmask)) == (w['generated_sha256'],v['weights_sha256'],w['weights_sha256'])
        narrow = np.load(mask)
        wide = np.load(fullmask)
        assert narrow.shape == wide.shape == (w['height'],w['width'])
        assert np.isin(narrow,[0,1]).all() and np.all(narrow <= wide) and narrow.sum()>0
        (new/w['image']).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image,new/w['image'])
        shutil.copyfile(mask,new/w['weights'])
        rows.append(dict(w,weights_sha256=v['weights_sha256'],effective_fraction=float(narrow.mean())))
    write(new/obsfile, rows)
    print('Prepared four paired views; mean mask fraction',np.mean([r['effective_fraction'] for r in rows]),flush=True)

def compare():
    def metrics(root):
        return read(root/'evaluation/generated1/metrics.json')
    m=metrics(new)
    training=read(new/'models/generated1/training.json')
    assert (training['real_updates'],training['pseudo_updates'],m['count']) == (1500,500,39)
    schedule=read(new/'models/generated1/sampling.json')
    summary={'scene':scene,'seed':0,'branch':branch,'metrics':{k:m[k] for k in ('PSNR','SSIM','LPIPS')},'paired':{}}
    for variant in ['gain','warp']:
        folder=base/variant
        other=metrics(folder)
        assert all(m[k]==other[k] for k in ('count','protocol_sha256','camera_mapping_sha256','metric_protocol'))
        other_schedule=read(folder/'models/generated1/sampling.json')
        assert all(schedule[k]==other_schedule[k] for k in ['real_schedule','updates'])
        assert [x['name'] for x in m['per_image']]==[x['name'] for x in other['per_image']]
        summary['paired'][variant]={}
        for k in ('PSNR','SSIM','LPIPS'):
            diffs=np.array([x[k]-y[k] for x,y in zip(m['per_image'],other['per_image'])])
            wins=(diffs<0) if k=='LPIPS' else (diffs>0)
            summary['paired'][variant][k]={'delta':m[k]-other[k],'wins':int(wins.sum())}
    write(experiment/'results.json',summary)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    phase=sys.argv[1]
    if phase=='prepare':prepare()
    elif phase=='compare':compare()
    else:f.optimize(scene,branch,phase)
