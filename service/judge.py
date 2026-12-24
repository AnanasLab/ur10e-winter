import sys,json,time,argparse
from pathlib import Path
from service.projects import validate,sha
from evaluators import run
from sorbonne_control.runner import encode

def judge(path,out,seeds,limit,*,capture_output=False,record_session=False):
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    blob=path.read_bytes()
    root=out/'project'
    meta=validate(blob,root)
    summary=dict(backend='isaac',ranked=False,team=meta['team'],task=meta['task'],sha256=sha(blob),episodes=[])
    for i,seed in enumerate(seeds):
        name='participant.log' if i==0 else f'participant-{i}.log'
        r=run(root,meta,seed,out/str(i),limit,log_path=out/name if capture_output else None,
              record_session=record_session)
        (out/str(i)/'result.json').write_text(encode(r))
        row={k:r[k] for k in ('seed','status','score','maximum','stop_tick','commands') if k in r}
        summary['episodes'].append(row)
        print(encode(row),flush=True)
        (out/'summary.json').write_text(encode(summary))
        if r['status'].startswith(('startup_error','policy_error')):raise RuntimeError(r['status'])
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('project',type=Path);a.add_argument('out',type=Path)
    a.add_argument('--seeds',type=int,nargs='+',default=[0]);a.add_argument('--limit',type=float,default=420)
    a.add_argument('--record-session', action='store_true',
                   help='Save the full Isaac SQLite session including lossless camera frames')
    p=a.parse_args()
    judge(p.project,p.out,p.seeds,p.limit,record_session=p.record_session)
