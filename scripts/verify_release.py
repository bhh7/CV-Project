"""CPU-only integrity checks for the public evidence selection; no training."""
from pathlib import Path
import ast, csv, hashlib, json, math, re
from urllib.parse import unquote

ROOT=Path(__file__).resolve().parents[1]

def load(name):
    with (ROOT/'results'/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))

def main():
    expected={'part1_final.csv':21,'part2_baseline.csv':6,'part3_main.csv':21,
              'part3_seed_repeats.csv':24,'part3_development_per_image.csv':99,
              'part3_development_means.csv':33,'supplementary_planning.csv':6}
    for file,count in expected.items():
        rows=load(file);assert len(rows)==count,(file,len(rows))
        for r in rows:
            assert all(math.isfinite(float(r[k])) for k in ['PSNR','SSIM','LPIPS']),file
            assert 0<=float(r['SSIM'])<=1 and float(r['LPIPS'])>=0,file
    mainrows=load('part3_main.csv')
    for scene in ['Re10k-1','Dl3dv-2','Waymo-405841']:
        cohort=[r for r in mainrows if r['scene']==scene]
        assert {(r['variant'],r['round']) for r in cohort}=={('initial','0')}|{(v,str(n)) for v in ['control','gated','direct'] for n in [1,2]}
        assert len({r['count'] for r in cohort})==1
    repeats=load('part3_seed_repeats.csv')
    assert len({(r['scene'],r['seed'],r['round'],r['variant']) for r in repeats})==24
    for r in repeats:
        if r['seed']=='0':
            same=next(x for x in mainrows if all(x[k]==r[k] for k in ['scene','round','variant']))
            assert all(same[k]==r[k] for k in ['PSNR','SSIM','LPIPS','model_sha256'])
    per=load('part3_development_per_image.csv')
    for mean in load('part3_development_means.csv'):
        subset=[r for r in per if r['scene']==mean['scene'] and r['variant']==mean['variant']]
        assert len(subset)==3
        for k in ['PSNR','SSIM','LPIPS']:assert abs(sum(float(r[k]) for r in subset)/3-float(mean[k]))<1e-12
    for p in ROOT.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
    for p in ROOT.rglob('*.json'):json.loads(p.read_text(encoding='utf-8'))
    for p in ROOT.rglob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8')):
            if '://' in target or target.startswith('#'):continue
            target=unquote(target.split('#')[0]);assert (p.parent/target).exists(),(p,target)
    index=ROOT/'results/release_checksums.json'
    if index.exists():
        for name,digest in json.loads(index.read_text()).items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,('checksum',name)
    print('PASS: cohorts, finite metrics, seed-0 identity, diagnostic means, Python syntax, JSON, local links, release hashes')

if __name__=='__main__':main()
