"""Independent local review of the new selected-R0 two-round Part3 experiment."""
import csv,hashlib,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(sys.base_prefix)/'Lib/site-packages'))
import numpy as np
from PIL import Image
from watch_part3 import LOCAL,write
CTL=LOCAL/'outputs/part3_selected_re10k_20261125_v1'
GT=LOCAL.parent/'final_backups/20261114_234218_309420_verify_all_279_colleague_RGBs_and_author_cameras_then_freeze_personal_data_copy_d7e3d1/artifacts/images'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    while True:
        state=read(CTL/'controller.json')
        failed=[k for k,v in state['phases'].items() if v['status']=='failed']
        if failed:raise RuntimeError('Preserved Part3 failure requires debugging: '+str(failed))
        if state.get('status')=='complete':break
        print(json.dumps({'event':'waiting_for_new_Part3_archives','phases':{k:v['status'] for k,v in state['phases'].items()}}),flush=True);time.sleep(30)
    backup=Path(state['phases']['validate_initial_0_v1']['backup']);assert read(backup/'artifact_sync.json')['sha256_verified']
    for e in read(backup/'artifact_manifest.json'):
        p=backup/'artifacts'/e['path'];assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256']
    art=backup/'artifacts';result=read(art/'results.json');assert result['validated'] and len(result['rows'])==7
    config=read(art/'config.json');pr=read(art/'base/Re10k-1/protocol.json');test=pr['test']
    assert len(test)==35 and len(pr['keyframes'])==10
    rows=[];review=[];folders={};mapping_hashes=set()
    for row in result['rows']:
        variant=row['variant'];rr=row['round'];folder=art/'base/Re10k-1' if variant=='initial' else art/'Re10k-1'/variant
        stage='initial' if rr==0 else ('control' if variant=='control' else 'generated')+str(rr)
        checkpoint=folder/'models'/stage/'checkpoint.pth';metrics=read(folder/'evaluation'/stage/'metrics.json')
        assert metrics['model_sha256']==row['model_sha256']==sha(checkpoint)
        assert metrics['protocol_sha256']==sha(folder/'protocol.json') and metrics['count']==35
        assert metrics['config_sha256']==sha(art/'config.json')
        assert [x['name'] for x in metrics['per_image']]==test
        mapping_hashes.add(metrics['camera_mapping_sha256'])
        pixels=folder/'evaluation'/stage/f'test/ours_{rr*2000}';diff=[]
        for item in metrics['per_image']:
            pred=pixels/'renders'/f'{item["ordinal"]:05d}.png';gt=pixels/'gt'/pred.name
            a=np.asarray(Image.open(pred).convert('RGB'));b=np.asarray(Image.open(gt).convert('RGB'));original=GT/item['name']
            assert sha(original)==pr['sha256'][item['name']]
            assert a.shape==b.shape==(256,256,3) and np.array_equal(b,np.asarray(Image.open(original).convert('RGB')))
            mse=np.mean(((a.astype(np.float64)-b.astype(np.float64))/255)**2)
            diff.append(abs(-10*math.log10(max(mse,1e-12))-item['PSNR']))
        assert max(diff)<5e-6
        rows.append({'variant':variant,'round':rr,'iteration':rr*2000,'test_images':35,**{k:metrics[k] for k in ['PSNR','SSIM','LPIPS']}})
        folders[variant,rr]=pixels
        review.append({'variant':variant,'round':rr,'pairs':35,'max_independent_PSNR_error':max(diff)})
    assert len(mapping_hashes)==1,'Different test camera mapping across branches'
    delta=[]
    for rr in [1,2]:
        control=next(r for r in rows if r['variant']=='control' and r['round']==rr)
        for variant in ['gated','direct']:
            current=next(r for r in rows if r['variant']==variant and r['round']==rr)
            delta.append({'variant':variant,'round':rr,**{k:current[k]-control[k] for k in ['PSNR','SSIM','LPIPS']}})
    with (CTL/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report={'verification_status':'passed','rows':rows,'generated_minus_matched_control':delta,
        'verified_render_GT_pairs':sum(x['pairs'] for x in review),'review':review,'final_archive':str(backup),
        'same_test_camera_mapping':True,'frozen_configuration':config,
        'limits':'New seed0 selected-R0 cohort, not a Part3 end-to-end multi-seed result. Matched update counts/common real slots, not real supervision or total compute. Native Part2 and flat Part3 metric values must not be mixed.'}
    write(CTL/'verified_results.json',report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,5,figsize=(15,9))
    titles=['GT','New selected R0','Real-only round2','Gated round2','Direct round2']
    for r,i in enumerate([0,17,34]):
        name=f'{i:05d}.png';paths=[folders['initial',0]/'gt'/name,folders['initial',0]/'renders'/name,
            folders['control',2]/'renders'/name,folders['gated',2]/'renders'/name,folders['direct',2]/'renders'/name]
        for c,p in enumerate(paths):
            axes[r,c].imshow(Image.open(p));axes[r,c].axis('off')
            if r==0:axes[r,c].set_title(titles[c],fontsize=10)
    fig.suptitle('New Re10k selected-R0 cohort: two rounds,4000 matched updates; fixed first/middle/last test views')
    fig.tight_layout();fig.savefig(CTL/'round2_comparison.png',dpi=130);plt.close(fig)
    print(json.dumps({'verification_status':'passed','pairs':report['verified_render_GT_pairs'],'rows':rows,'delta':delta},indent=2),flush=True)
if __name__=='__main__':main()
