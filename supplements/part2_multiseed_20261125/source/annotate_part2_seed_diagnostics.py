"""Attach evaluation-only calibration observations after all fixed-seed runs finish."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];CTL=ROOT/'outputs/part2_quality_multiseed_20261125_v1'
def main():
    path=CTL/'multiseed_summary.json';summary=json.loads(path.read_text());assert summary['verification_status']=='passed'
    art=Path(summary['recovery_archive'])/'artifacts';art0=Path(summary['seed0_archive'])/'artifacts';diagnostics=[]
    for seed in [0,1,2]:
        root=art0 if seed==0 else art/f'seed{seed}'
        for variant in ['uniform','quality']:
            meta=json.loads((root/variant/'model/metadata.json').read_text());train=json.loads((root/variant/'model.summary.json').read_text());audit=train['train_geometry_audits'][0]
            diagnostics.append({'seed':seed,'variant':variant,'estimated_focal_px':meta['config']['f'],
                'train_reprojection_median_px':audit['residual_median_px'],'train_reprojection_p90_px':audit['residual_p90_px'],
                'deterministic_poses':train['original_args']['deterministic_poses']})
    refs=ROOT.parent/'final_backups/20261114_234218_309420_verify_all_279_colleague_RGBs_and_author_cameras_then_freeze_personal_data_copy_d7e3d1/artifacts/sparse'
    cameras=next(refs.rglob('cameras.txt'));lines=[l.split() for l in cameras.read_text().splitlines() if l.strip() and not l.startswith('#')]
    assert all(r[1:4]==['PINHOLE','256','256'] for r in lines)
    assert len({tuple(r[4:]) for r in lines})==1;fx,fy,cx,cy=map(float,lines[0][4:])
    final={r['variant']:r for r in summary['aggregate'] if r['additional_steps']==1000}
    deltas={k:final['quality'][k]['mean']-final['uniform'][k]['mean'] for k in ['PSNR','SSIM','LPIPS']}
    summary.update(conclusion='Single-seed improvement is not stable: quality selection wins2/3 seeds but is worse on three-seed mean PSNR/SSIM/LPIPS; retain as an ablation, not a replacement main baseline.',
        final_mean_quality_minus_uniform=deltas,
        all_six_final_low_alpha_and_uncovered_black_zero=all(r['black_uncovered_fraction']==0 and r['alpha_lt_0_1_fraction']==0 for r in summary['rows'] if r['additional_steps']==1000),
        focal_diagnostic={'runs':diagnostics,'provided_reference_fx_px':fx,'provided_reference_fy_px':fy,
            'provided_reference_principal_point':[cx,cy],'reference_kind':'Author-estimated, not sensor calibration ground truth',
            'usage':'Evaluation-only after all reconstructions finished; never used for training, hyperparameters, R0 selection or seed choice. Association is not a causal proof.'},
        reproducibility_note='Native deterministic_poses=False, as in seed0. These are fresh end-to-end repeats with different global seeds, not a bitwise deterministic or solely seed-causal experiment.')
    temp=path.with_name(path.name+'.partial');temp.write_text(json.dumps(summary,indent=2)+'\n');temp.replace(path)
    print(json.dumps({'conclusion':summary['conclusion'],'final_mean_quality_minus_uniform':deltas},indent=2))
if __name__=='__main__':main()
