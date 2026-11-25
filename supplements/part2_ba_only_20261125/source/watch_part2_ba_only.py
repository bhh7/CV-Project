"""CPU-stage now; serialize three BA-only camera trials after the verified focal cohort."""
import getpass,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(sys.base_prefix)/'Lib/site-packages'))
from backup_run import create_backup
from watch_part3 import Session,LOCAL,REMOTE,sha,write,now
from part2_archive import archive
RUN='part2_ba_only_20261125_v1';EXP=REMOTE+'/experiments/'+RUN;CTL=LOCAL/'outputs'/RUN
OWN=['scripts/run_part2_ba_only.py','scripts/watch_part2_ba_only.py']
SHARED=['scripts/run_part2_focal_stability_resource_v2.py','scripts/native_launch_part2_quality.py',
    'scripts/evaluate_part2_quality.py','scripts/check_part2_optimizer_exports.py','scripts/part2_archive.py']
SOURCES=OWN+SHARED
def tasks():
    yield 'prepare',None
    for seed in [0,1,2]:
        for phase in ['train','evaluate','validate']:yield phase,seed
def wait_focal():
    root=LOCAL/'outputs/part2_focal_stability_20261125_v1';last=None
    while True:
        state=json.loads((root/'controller.json').read_text())
        failed=[k for k,v in state['phases'].items() if v['status']=='failed']
        if failed:raise RuntimeError('Review preserved focal failure before a second GPU cohort: '+str(failed))
        marker=root/'analysis_completion.json'
        if state.get('status')=='complete' and marker.exists():
            m=json.loads(marker.read_text());assert m['status']=='complete'
            assert all(sha(root/n)==h for n,h in m['outputs_sha256'].items())
            assert json.loads((root/'verified_results.json').read_text())['verification_status']=='passed';return
        progress={k:v['status'] for k,v in state['phases'].items()}
        if progress!=last:print(json.dumps({'event':'waiting_for_verified_focal_cohort','phases':progress}),flush=True);last=progress
        time.sleep(30)
def main():
    path=CTL/'controller.json';state=json.loads(path.read_text()) if path.exists() else {'started_utc':now(),'phases':{}}
    s=Session(getpass.getpass('SSH password (memory only): '))
    try:
        snap=create_backup(LOCAL,'part2_ba_only_deploy')
        # Shared files are in use by the focal queue. Verify and reuse them;
        # even overwriting with identical bytes could race a Python import/hash.
        for rel in SHARED:
            actual=s.call('import pathlib,hashlib,json;print(json.dumps(hashlib.sha256(pathlib.Path('+repr(REMOTE+'/'+rel)+').read_bytes()).hexdigest()))')
            assert actual==sha(LOCAL/rel),'Shared active source differs; never overwrite it: '+rel
        for rel in OWN:s.upload(LOCAL/rel,rel)
        s.upload(CTL/'spec.json','experiments/'+RUN+'/spec.json');state['deployment_backup']=str(snap);write(path,state)
        for phase,seed in tasks():
            phaseid='_'.join(str(x) for x in [phase,seed,'v1'] if x is not None);old=state['phases'].get(phaseid)
            if old and old['status']=='archived':continue
            if old and old['status']=='failed':raise RuntimeError('Preserved failure needs diagnosis: '+phaseid)
            if phase!='prepare':wait_focal()
            if old:snap=Path(old['backup'])
            else:
                snap=create_backup(LOCAL,'part2_ba_only_'+phaseid);manifest=json.loads((snap/'manifest.json').read_text())
                receipt={'phase_id':phaseid,'snapshot_status':manifest['status'],'crc_verified':manifest['snapshot']['crc_verified'],
                    'snapshot_sha256':manifest['snapshot']['sha256'],'backup':str(snap),'source_sha256':{r:sha(LOCAL/r) for r in SOURCES}}
                rp=CTL/(phaseid+'.receipt.json');write(rp,receipt);remote_receipt=EXP+'/receipts/'+rp.name;s.upload(rp,'experiments/'+RUN+'/receipts/'+rp.name)
                spec=json.loads((CTL/'spec.json').read_text());argv=[spec['python'],'-u',REMOTE+'/scripts/run_part2_ba_only.py','--phase',phase,'--phase-id',phaseid,'--receipt',remote_receipt]
                if seed is not None:argv+=['--seed',str(seed)]
                worker=s.call('import pathlib,subprocess,json,os;r=pathlib.Path('+repr(EXP)+');p=r/"logs"/'+repr(phaseid+'.log')+';p.parent.mkdir(parents=True,exist_ok=True);env=os.environ.copy();env["PYTHONDONTWRITEBYTECODE"]="1"\nwith p.open("xb") as f:q=subprocess.Popen('+repr(argv)+',env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)\nprint(json.dumps({"pid":q.pid,"log":str(p)}))')
                state['phases'][phaseid]={'status':'running','phase':phase,'seed':seed,'backup':str(snap),**worker};write(path,state)
            while True:
                pid=state['phases'][phaseid]['pid']
                code='import pathlib,json,os;p=pathlib.Path('+repr(EXP+'/phases/'+phaseid+'/completion.json')+');q=pathlib.Path("/proc")/str('+str(pid)+');alive=False\n'
                code+='try:\n a=(q/"cmdline").read_bytes().split(b"\\0");alive=q.stat().st_uid==os.getuid() and '+repr(phaseid.encode())+' in a and any(x.endswith(b"/run_part2_ba_only.py") for x in a) and (q/"stat").read_text().rsplit(") ",1)[1].split()[0]!="Z"\nexcept (FileNotFoundError,PermissionError,ProcessLookupError):pass\n'
                code+='print(json.dumps({"completion":json.loads(p.read_text()) if p.exists() and p.stat().st_size else None,"alive":alive}))'
                probe=s.call(code);result=probe['completion']
                if result:break
                if not probe['alive']:
                    state['phases'][phaseid].update(status='failed',completion={'status':'failed','reason':'Own worker exited before completion'});write(path,state)
                    entries=archive(s,EXP,snap);raise RuntimeError('Exited worker archived: '+phaseid)
                print(json.dumps({'utc':now(),'event':'waiting','phase':phaseid}),flush=True);time.sleep(30)
            entries=archive(s,EXP,snap);state['phases'][phaseid].update(status='archived' if result['status']=='complete' else 'failed',completion=result,files=len(entries));write(path,state)
            print(json.dumps({'event':'archived','phase':phaseid,'files':len(entries),**result}),flush=True)
            if result['status']!='complete':raise RuntimeError('Failed phase fully archived: '+phaseid)
        state.update(status='complete',completed_utc=now());write(path,state)
    finally:s.client.close()
if __name__=='__main__':main()
