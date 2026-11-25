"""Verify three predeclared BA-only trials against all preserved uniform baselines."""
import csv,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(sys.base_prefix)/'Lib/site-packages'))
import numpy as np
from PIL import Image
from finish_part2_focal_stability import read,sha,GT,LOCAL,write
CTL=LOCAL/'outputs/part2_ba_only_20261125_v1'
def main():
    last=None
    while not (CTL/'controller.json').exists():time.sleep(5)
    while True:
        state=read(CTL/'controller.json')
        failed=[k for k,v in state['phases'].items() if v['status']=='failed']
        if failed:raise RuntimeError('BA-only failure retained; no seed dropped: '+str(failed))
        if state.get('status')=='complete':break
        progress={k:v['status'] for k,v in state['phases'].items()}
        if progress!=last:print(json.dumps({'event':'waiting_for_BA_only_archives','phases':progress}),flush=True);last=progress
        time.sleep(30)
    final=Path(state['phases']['validate_2_v1']['backup']);spec=read(CTL/'spec.json');comparison=spec['comparison']
    archives=[final,Path(comparison['legacy_seed0_archive']),Path(comparison['legacy_seed12_archive'])]
    for archive in archives:
        assert read(archive/'artifact_sync.json')['sha256_verified']
        for e in read(archive/'artifact_manifest.json'):
            p=archive/'artifacts'/e['path'];assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256']
    art=final/'artifacts';pr=read(art/'source_protocol.json');selection=read(art/'selection.json');rows=[];review=[];folders={};cli=[]
    assert len(pr['full'])==244 and len(pr['test'])==35 and len(selection['uniform'])==10
    for seed in [0,1,2]:
        old=archives[1]/'artifacts' if seed==0 else archives[2]/f'artifacts/seed{seed}'
        legacy=read(old/'uniform/model.summary.json')
        for policy in ['baseline','ba_only']:
            root=old if policy=='baseline' else art/f'seed{seed}'
            summary=read(root/'uniform/model.summary.json');assert summary['state']=='completed'
            assert summary['input_names']==selection['uniform'] and summary['launcher_args']['seed']==seed
            assert not summary['original_args']['deterministic_poses'] and not summary['original_args']['fix_focal']
            assert summary['original_args']['init_focal']==-1
            if policy=='ba_only':
                assert read(root/'optimizer_export_validation.json')['status']=='passed'
                assert summary['original_args']['lr_poses']==0 and not summary['original_args']['display_runtimes']
                changes={k for k in set(legacy['original_args'])|set(summary['original_args']) if legacy['original_args'].get(k)!=summary['original_args'].get(k)}
                assert changes<={'source_path','model_path','lr_poses','display_runtimes'},changes
                cli.append({'seed':seed,'changes':{k:{'baseline':legacy['original_args'].get(k),'new':summary['original_args'].get(k)} for k in sorted(changes)}})
            assert summary['counts']['real_only']['gaussian_optimizer_step_successes']==1000
            evaluation=root/'evaluation/uniform';stages=read(evaluation/'results.json');assert len(stages)==3
            for i,result in enumerate(stages):
                step=[0,300,1000][i];model=root/'uniform/model'
                if step:model=model/f'refine_{step:06d}'
                label=f'{i:02d}_{Path(result["model"]).parent.name}_{Path(result["model"]).name}'
                folder=evaluation/label;data=list(csv.DictReader((folder/'per_image.csv').open()))
                assert [r['name'] for r in data]==pr['test'] and result['test_frames']==35 and result['models_unchanged']
                assert {n:sha(model/n) for n in ['metadata.json','hierarchy.ply']}==result['model_hashes']
                errors=[]
                for item in data:
                    p=folder/'renders'/item['name'];gt=GT/item['name'];assert sha(p)==item['render_sha256'] and sha(gt)==pr['sha256'][item['name']]
                    a=np.asarray(Image.open(p).convert('RGB'));b=np.asarray(Image.open(gt).convert('RGB'));assert a.shape==b.shape==(256,256,3)
                    mse=np.mean(((a.astype(np.float64)-b.astype(np.float64))/255)**2);errors.append(abs(-10*math.log10(max(mse,1e-12))-float(item['PSNR'])))
                    assert abs(float((a.max(-1)<12).mean())-float(item['black_fraction']))<1e-12 and (folder/'alpha'/item['name']).exists()
                assert max(errors)<5e-6
                row={'seed':seed,'policy':policy,'additional_steps':step,'saved_cameras':result['alignment']['saved_keyframes'],
                    'test_images':35,'mapping_updates':summary['counts']['mapping']['gaussian_optimizer_step_successes'],
                    'focal_px':read(model/'metadata.json')['config']['f'],'photometric_pose_lr':summary['original_args']['lr_poses'],
                    **{k:result['metrics'][k] for k in ['PSNR','SSIM','LPIPS','black_fraction','black_uncovered_fraction','alpha_lt_0_1_fraction']},
                    'ATE_reference_units':result['alignment']['ate_rmse_reference_units']}
                rows.append(row);folders[seed,policy,step]=folder
                review.append({'seed':seed,'policy':policy,'step':step,'pairs':35,'max_independent_PSNR_error':max(errors)})
    metrics=['PSNR','SSIM','LPIPS','ATE_reference_units','focal_px'];aggregate=[];paired=[]
    for step in [0,300,1000]:
        for policy in ['baseline','ba_only']:
            group=[r for r in rows if r['policy']==policy and r['additional_steps']==step];assert len(group)==3
            aggregate.append({'policy':policy,'additional_steps':step,'n_runs':3,**{k:{'mean':float(np.mean([r[k] for r in group])),
                'sample_std':float(np.std([r[k] for r in group],ddof=1)),'min':float(min(r[k] for r in group)),'max':float(max(r[k] for r in group))} for k in metrics}})
    for seed in [0,1,2]:
        group={r['policy']:r for r in rows if r['seed']==seed and r['additional_steps']==1000}
        paired.append({'seed':seed,**{k:group['ba_only'][k]-group['baseline'][k] for k in metrics},
            'mapping_budget_matched':group['ba_only']['mapping_updates']==group['baseline']['mapping_updates']})
    finals={r['policy']:r for r in aggregate if r['additional_steps']==1000}
    delta={k:finals['ba_only'][k]['mean']-finals['baseline'][k]['mean'] for k in metrics}
    favourable=delta['PSNR']>0 and delta['SSIM']>0 and delta['LPIPS']<0
    conclusion=('All three mean image metrics numerically favour BA-only camera updates in this predeclared single-scene three-run comparison; independent-scene replication is required.' if favourable else
        'Mean image metrics are mixed or negative; no consistent overall gain from the BA-only camera-update path is established.')
    if not all(r['mapping_budget_matched'] for r in paired):conclusion+=' Actual mapping budgets differ; do not attribute differences solely to the camera-update path.'
    with (CTL/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report={'verification_status':'passed','verified_test_pairs':sum(r['pairs'] for r in review),'rows':rows,'aggregate':aggregate,
        'review':review,'paired_final_BA_only_minus_baseline':paired,'final_mean_difference':delta,'conclusion':conclusion,
        'native_cli_differences':cli,'recovery_archive':str(final),'legacy_archives':[str(x) for x in archives[1:]],
        'limits':'One scene and3 repeats; native deterministic_poses=False. lr_poses=0 also selects plain-Rt camera storage. BA still estimates unknown cameras. New allocator0.18 vs legacy0.20, legacy seed0 tqdm timing display differs; not a strict speed or bitwise experiment. No reference cameras used in training and no test-based tuning.',
        'baseline_pair_overlap':'315 baseline stage pairs also appear in the focal cohort; verification counts across cohorts must not be summed as unique observations.'}
    write(CTL/'verified_results.json',report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,3.7))
    for ax,key in zip(axes,['PSNR','SSIM','LPIPS']):
        for policy in ['baseline','ba_only']:
            ax.plot([0,1,2],[next(r[key] for r in rows if r['seed']==s and r['policy']==policy and r['additional_steps']==1000) for s in [0,1,2]],marker='o',label=policy)
        ax.set_xticks([0,1,2]);ax.set_xlabel('Reconstruction seed');ax.set_ylabel(key);ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle('Same uniform10 input RGBs: native joint camera updates vs BA-only; +1000 real updates');fig.tight_layout()
    fig.savefig(CTL/'ba_only_multiseed_comparison.png',dpi=150);plt.close(fig)
    outputs=['verified_results.json','results.csv','ba_only_multiseed_comparison.png']
    write(CTL/'analysis_completion.json',{'status':'complete','source_sha256':sha(__file__),'outputs_sha256':{n:sha(CTL/n) for n in outputs}})
    print(json.dumps({'verification_status':'passed','pairs':630,'final_aggregate':list(finals.values()),'delta':delta,'conclusion':conclusion},indent=2),flush=True)
if __name__=='__main__':main()
