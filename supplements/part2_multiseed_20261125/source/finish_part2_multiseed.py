"""Verify all630 archived test pairs; summarize reconstruction seeds without selecting a winner seed."""
import csv,hashlib,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(sys.base_prefix)/'Lib/site-packages'))
import numpy as np
from PIL import Image
from watch_part3 import LOCAL,write
CTL=LOCAL/'outputs/part2_quality_multiseed_20261125_v1'
GT=LOCAL.parent/'final_backups/20261114_234218_309420_verify_all_279_colleague_RGBs_and_author_cameras_then_freeze_personal_data_copy_d7e3d1/artifacts/images'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    while True:
        state=read(CTL/'controller.json')
        failed=[k for k,v in state['phases'].items() if v['status']=='failed']
        if failed:raise RuntimeError('Failed seed retained; review before continuation: '+str(failed))
        if state.get('status')=='complete':break
        print(json.dumps({'event':'waiting_for_archived_seed_reconstructions','phases':{k:v['status'] for k,v in state['phases'].items()}}),flush=True);time.sleep(30)
    final=Path(state['phases']['validate_2_v1']['backup']);assert read(final/'artifact_sync.json')['sha256_verified']
    for row in read(final/'artifact_manifest.json'):
        p=final/'artifacts'/row['path'];assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256']
    art=final/'artifacts';spec=read(CTL/'spec.json');pr=read(art/'source_protocol.json');test=pr['test']
    source0=Path(spec['seed0_reference_archive'])/'artifacts'
    rows=[];reviews=[]
    for seed in [0,1,2]:
        root=source0 if seed==0 else art/f'seed{seed}'
        if seed:assert read(root/'optimizer_export_validation.json')['status']=='passed'
        for variant in ['uniform','quality']:
            folder=root/'evaluation'/variant;results=read(folder/'results.json');assert len(results)==3
            summary=read(root/variant/'model.summary.json');assert summary['state']=='completed'
            for i,result in enumerate(results):
                label=f'{i:02d}_{Path(result["model"]).parent.name}_{Path(result["model"]).name}'
                stage=folder/label;data=list(csv.DictReader((stage/'per_image.csv').open()))
                assert [r['name'] for r in data]==test and result['test_frames']==35 and result['models_unchanged']
                differences=[]
                for r in data:
                    pred_path=stage/'renders'/r['name'];gt_path=GT/r['name']
                    assert sha(pred_path)==r['render_sha256'] and sha(gt_path)==pr['sha256'][r['name']]
                    pred=np.asarray(Image.open(pred_path).convert('RGB'));gt=np.asarray(Image.open(gt_path).convert('RGB'))
                    assert pred.shape==gt.shape==(256,256,3)
                    mse=np.mean(((pred.astype(np.float64)-gt.astype(np.float64))/255)**2)
                    value=-10*math.log10(max(mse,1e-12));differences.append(abs(value-float(r['PSNR'])))
                    assert abs(float((pred.max(-1)<12).mean())-float(r['black_fraction']))<1e-12
                    assert (stage/'alpha'/r['name']).is_file()
                assert max(differences)<5e-6
                model=root/variant/'model'
                if i:model=model/['','refine_000300','refine_001000'][i]
                assert {n:sha(model/n) for n in ['metadata.json','hierarchy.ply']}==result['model_hashes']
                row={'seed':seed,'variant':variant,'additional_steps':[0,300,1000][i],
                    'saved_cameras':result['alignment']['saved_keyframes'],'test_images':35,
                    'mapping_updates':summary['counts']['mapping']['gaussian_optimizer_step_successes'],
                    **{k:result['metrics'][k] for k in ['PSNR','SSIM','LPIPS','black_fraction','black_uncovered_fraction','alpha_lt_0_1_fraction']},
                    'ATE_reference_units':result['alignment']['ate_rmse_reference_units']}
                rows.append(row);reviews.append({'seed':seed,'variant':variant,'stage':i,'pairs':35,'max_independent_PSNR_error':max(differences)})
    aggregate=[]
    for step in [0,300,1000]:
        for variant in ['uniform','quality']:
            group=[r for r in rows if r['variant']==variant and r['additional_steps']==step];assert len(group)==3
            values={'variant':variant,'additional_steps':step,'seeds':[0,1,2],'n_reconstruction_runs':3}
            for key in ['PSNR','SSIM','LPIPS','black_fraction','ATE_reference_units']:
                v=np.array([r[key] for r in group]);values[key]={'mean':float(v.mean()),'sample_std':float(v.std(ddof=1)),'min':float(v.min()),'max':float(v.max())}
            aggregate.append(values)
    paired=[]
    for seed in [0,1,2]:
        u=next(r for r in rows if r['seed']==seed and r['variant']=='uniform' and r['additional_steps']==1000)
        q=next(r for r in rows if r['seed']==seed and r['variant']=='quality' and r['additional_steps']==1000)
        paired.append({'seed':seed,**{k:q[k]-u[k] for k in ['PSNR','SSIM','LPIPS']},
            'all_cameras_registered':u['saved_cameras']==q['saved_cameras']==10,'mapping_updates_matched':u['mapping_updates']==q['mapping_updates']})
    with (CTL/'per_seed_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report={'verification_status':'passed','verified_test_pairs':sum(r['pairs'] for r in reviews),
        'max_independent_PSNR_error':max(r['max_independent_PSNR_error'] for r in reviews),'rows':rows,'aggregate':aggregate,
        'paired_final_quality_minus_uniform':paired,'review':reviews,'all_new_seed_optimizer_checks_passed':True,
        'recovery_archive':str(final),'seed0_archive':str(source0.parent),
        'scope':'One fixed Re10k scene and split, three fresh reconstruction seeds; fixed input identities, no best-seed selection. Screening reads244 training images; reconstruction uses10. Not a generalization claim across scenes.',
        'Part3_R0':'Predeclared selected seed0 mapping model, never picked using seed repetition scores.'}
    write(CTL/'multiseed_summary.json',report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for ax,key in zip(axes,['PSNR','SSIM','LPIPS']):
        for variant in ['uniform','quality']:
            ys=[next(r[key] for r in rows if r['seed']==s and r['variant']==variant and r['additional_steps']==1000) for s in [0,1,2]]
            ax.plot([0,1,2],ys,marker='o',label=variant)
        ax.set_xticks([0,1,2]);ax.set_xlabel('Reconstruction seed');ax.set_ylabel(key);ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle('Fixed Re10k split and10 reconstruction inputs; +1000 real updates');fig.tight_layout()
    fig.savefig(CTL/'multiseed_comparison.png',dpi=150);plt.close(fig)
    print(json.dumps({'verification_status':'passed','verified_test_pairs':report['verified_test_pairs'],'aggregate':aggregate,'paired_final':paired},indent=2),flush=True)
if __name__=='__main__':main()
