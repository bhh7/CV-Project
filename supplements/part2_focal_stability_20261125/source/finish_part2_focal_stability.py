"""Independently verify all27 stage evaluations; retain all seeds and mixed outcomes."""
import csv,hashlib,json,math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(sys.base_prefix)/'Lib/site-packages'))
import numpy as np
from PIL import Image
from watch_part3 import LOCAL,write
CTL=LOCAL/'outputs/part2_focal_stability_20261125_v1'
GT=LOCAL.parent/'final_backups/20261114_234218_309420_verify_all_279_colleague_RGBs_and_author_cameras_then_freeze_personal_data_copy_d7e3d1/artifacts/images'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    previous=None
    while True:
        state=read(CTL/'controller.json')
        failed=[k for k,v in state['phases'].items() if v['status']=='failed']
        if failed:raise RuntimeError('Preserved failure needs review; no seed has been dropped: '+str(failed))
        if state.get('status')=='complete':break
        progress={k:v['status'] for k,v in state['phases'].items()}
        if progress!=previous:print(json.dumps({'event':'waiting_for_verified_focal_runs','phases':progress}),flush=True);previous=progress
        time.sleep(30)
    final=Path(state['phases']['validate_2_v1']['backup']);assert read(final/'artifact_sync.json')['sha256_verified']
    spec=read(CTL/'spec.json');archives=[final,Path(spec['comparison']['legacy_seed0_archive']),Path(spec['comparison']['legacy_seed12_archive'])]
    for archive in archives:
        assert read(archive/'artifact_sync.json')['sha256_verified']
        for entry in read(archive/'artifact_manifest.json'):
            p=archive/'artifacts'/entry['path'];assert p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256']
    art=final/'artifacts';pr=read(art/'source_protocol.json');prior=read(art/'focal_prior.json');selection=read(art/'selection.json')
    assert len(pr['full'])==244 and len(pr['test'])==35
    assert [r['name'] for r in prior['source_images']]==selection['uniform']
    assert len(prior['fixed_adjacent_pairs'])==5 and prior['only_training_RGB_used'] and not prior['provided_intrinsics_or_poses_used']
    source0=archives[1]/'artifacts';source12=archives[2]/'artifacts'
    rows=[];reviews=[];folders={};summaries={};cli_differences=[]
    for seed in [0,1,2]:
        old=source0 if seed==0 else source12/f'seed{seed}'
        legacy=read(old/'uniform/model.summary.json')
        for policy in ['baseline','init_only','locked']:
            root=old if policy=='baseline' else art/f'seed{seed}'/policy
            if policy!='baseline':assert read(root/'optimizer_export_validation.json')['status']=='passed'
            summary=read(root/'uniform/model.summary.json');assert summary['state']=='completed'
            assert summary['input_names']==selection['uniform']
            if policy!='baseline':
                assert summary['original_args']['init_focal']==prior['focal_px']
                assert bool(summary['original_args']['fix_focal'])==(policy=='locked')
                # Directory relocation and the two preregistered focal knobs are the
                # only native CLI changes. Do not hide an accidental extra change.
                keys=set(legacy['original_args'])|set(summary['original_args'])
                differences={k for k in keys if legacy['original_args'].get(k)!=summary['original_args'].get(k)}
                assert differences<={'source_path','model_path','init_focal','fix_focal','display_runtimes'},differences
                assert not summary['original_args']['display_runtimes']
                cli_differences.append({'seed':seed,'policy':policy,
                    'changes':{k:{'baseline':legacy['original_args'].get(k),'new':summary['original_args'].get(k)} for k in sorted(differences)},
                    'logging_note':'Legacy seed0 additionally displays runtime values in tqdm; both new arms disable that display flag. No strict speed or bitwise comparison is claimed.'})
            assert summary['launcher_args']['seed']==seed and not summary['original_args']['deterministic_poses']
            summaries[seed,policy]=summary
            evaluation=root/'evaluation/uniform';stages=read(evaluation/'results.json');assert len(stages)==3
            for ordinal,result in enumerate(stages):
                step=[0,300,1000][ordinal];model=root/'uniform/model'
                if step:model=model/f'refine_{step:06d}'
                label=f'{ordinal:02d}_{Path(result["model"]).parent.name}_{Path(result["model"]).name}'
                stage=evaluation/label;per_image=list(csv.DictReader((stage/'per_image.csv').open()))
                assert [r['name'] for r in per_image]==pr['test'] and result['test_frames']==35 and result['models_unchanged']
                assert {n:sha(model/n) for n in ['metadata.json','hierarchy.ply']}==result['model_hashes']
                errors=[]
                for item in per_image:
                    pred=stage/'renders'/item['name'];gt=GT/item['name']
                    assert sha(pred)==item['render_sha256'] and sha(gt)==pr['sha256'][item['name']]
                    a=np.asarray(Image.open(pred).convert('RGB'));b=np.asarray(Image.open(gt).convert('RGB'))
                    assert a.shape==b.shape==(256,256,3)
                    mse=np.mean(((a.astype(np.float64)-b.astype(np.float64))/255)**2)
                    errors.append(abs(-10*math.log10(max(mse,1e-12))-float(item['PSNR'])))
                    assert abs(float((a.max(-1)<12).mean())-float(item['black_fraction']))<1e-12
                    assert (stage/'alpha'/item['name']).exists()
                assert max(errors)<5e-6
                meta=read(model/'metadata.json');f=meta['config']['f']
                if policy=='locked':assert abs(f-prior['focal_px'])<2e-5
                geometry=summary['train_geometry_audits'][ordinal]
                row={'seed':seed,'policy':policy,'additional_steps':step,'saved_cameras':result['alignment']['saved_keyframes'],
                    'test_images':35,'mapping_updates':summary['counts']['mapping']['gaussian_optimizer_step_successes'],
                    'focal_px':f,'train_reprojection_median_px':geometry['residual_median_px'],
                    **{k:result['metrics'][k] for k in ['PSNR','SSIM','LPIPS','black_fraction','black_uncovered_fraction','alpha_lt_0_1_fraction']},
                    'ATE_reference_units':result['alignment']['ate_rmse_reference_units']}
                rows.append(row);folders[seed,policy,step]=stage
                reviews.append({'seed':seed,'policy':policy,'step':step,'pairs':35,'max_independent_PSNR_error':max(errors)})
    aggregate=[];paired=[]
    metrics=['PSNR','SSIM','LPIPS','ATE_reference_units','focal_px','alpha_lt_0_1_fraction']
    for step in [0,300,1000]:
        for policy in ['baseline','init_only','locked']:
            group=[r for r in rows if r['policy']==policy and r['additional_steps']==step];assert len(group)==3
            aggregate.append({'policy':policy,'additional_steps':step,'n_runs':3,
                **{k:{'mean':float(np.mean([r[k] for r in group])),'sample_std':float(np.std([r[k] for r in group],ddof=1))} for k in metrics}})
    for seed in [0,1,2]:
        group={r['policy']:r for r in rows if r['seed']==seed and r['additional_steps']==1000}
        for arm,base in [('init_only','baseline'),('locked','baseline'),('locked','init_only')]:
            paired.append({'seed':seed,'contrast':arm+' minus '+base,**{k:group[arm][k]-group[base][k] for k in metrics},
                'mapping_budget_matched':group[arm]['mapping_updates']==group[base]['mapping_updates']})
    final_means={r['policy']:r for r in aggregate if r['additional_steps']==1000}
    contrasts={}
    for arm,base in [('init_only','baseline'),('locked','baseline'),('locked','init_only')]:
        delta={k:final_means[arm][k]['mean']-final_means[base][k]['mean'] for k in metrics}
        contrasts[arm+' minus '+base]=delta
    findings={}
    for name,delta in contrasts.items():
        favourable=delta['PSNR']>0 and delta['SSIM']>0 and delta['LPIPS']<0
        budgets=all(r['mapping_budget_matched'] for r in paired if r['contrast']==name)
        findings[name]={'all_three_image_means_favour_arm':favourable,'all_paired_mapping_budgets_match':budgets,
            'interpretation':('All three image means numerically favour the arm in this single-scene three-run comparison; independent-scene replication is required.' if favourable else
                'Mean image metrics are mixed or negative; this contrast does not establish an overall improvement.')}
        if not budgets:findings[name]['interpretation']+=' Actual mapping workloads differ, so quality differences cannot be attributed solely to the focal policy.'
    interpretation=('Primary locked minus init_only: '+findings['locked minus init_only']['interpretation']+
        ' Secondary init_only minus baseline: '+findings['init_only minus baseline']['interpretation'])
    with (CTL/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report={'verification_status':'passed','verified_test_pairs':sum(r['pairs'] for r in reviews),'review':reviews,'rows':rows,'aggregate':aggregate,
        'paired_final_differences':paired,'final_mean_contrasts':contrasts,'findings_by_contrast':findings,
        'conclusion':interpretation,'focal_prior':prior,'native_cli_differences_from_legacy':cli_differences,
        'recovery_archive':str(final),'legacy_archives':[str(p) for p in archives[1:]],
        'scope':'Same uniform10 RGBs and244/35 course-derived split; native default deterministic_poses=False, no best-seed selection or target-based tuning.',
        'limits':'Locked focal variance is zero by construction, not evidence of improved image quality. One scene/three reconstruction repeats. CPU prior adds compute. New training allocator0.18 versus legacy0.20; legacy seed0 additionally displays tqdm timing. Not a strict speed or bitwise comparison. Native active-Adam exports checked, full CUDA native resume not tested.',
        'Part3':'No Part3 R0 replaced or selected using this experiment.'}
    write(CTL/'verified_results.json',report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,3.7))
    for ax,key in zip(axes,['PSNR','SSIM','LPIPS']):
        for policy in ['baseline','init_only','locked']:
            ax.plot([0,1,2],[next(r[key] for r in rows if r['seed']==s and r['policy']==policy and r['additional_steps']==1000) for s in [0,1,2]],marker='o',label=policy)
        ax.set_xticks([0,1,2]);ax.set_xlabel('Reconstruction seed');ax.set_ylabel(key);ax.grid(alpha=.2)
    axes[0].legend();fig.suptitle('Uniform10: default focal, training-only prior initialization, locked prior; +1000 updates');fig.tight_layout()
    fig.savefig(CTL/'focal_multiseed_comparison.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(3,4,figsize=(12,9))
    titles=['GT','Default focal','Prior init only','Locked prior']
    for rr,i in enumerate([0,17,34]):
        name=pr['test'][i];paths=[GT/name,*[folders[0,p,1000]/'renders'/name for p in ['baseline','init_only','locked']]]
        for c,p in enumerate(paths):
            axes[rr,c].imshow(Image.open(p));axes[rr,c].axis('off')
            if rr==0:axes[rr,c].set_title(titles[c])
    fig.suptitle('Predeclared seed0, fixed first/middle/last targets; not best-seed selection');fig.tight_layout()
    fig.savefig(CTL/'seed0_fixed_view_comparison.png',dpi=130);plt.close(fig)
    outputs=['verified_results.json','results.csv','focal_multiseed_comparison.png','seed0_fixed_view_comparison.png']
    write(CTL/'analysis_completion.json',{'status':'complete','source_sha256':sha(__file__),
        'outputs_sha256':{name:sha(CTL/name) for name in outputs}})
    print(json.dumps({'verification_status':'passed','pairs':report['verified_test_pairs'],'conclusion':interpretation,
        'final_aggregate':list(final_means.values()),'final_mean_contrasts':contrasts},indent=2),flush=True)
if __name__=='__main__':main()
