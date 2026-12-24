"""Read-only verification of the released ZIP, raw dispatch results, and judge events."""
from pathlib import Path
import csv, json, os, sys, hashlib, zipfile
from collections import Counter
S=Path(os.environ['S'])
OUT=S/'evidence'; RUN=S/'runs/submission'
sha=lambda x:hashlib.sha256(x).hexdigest()
ids=list(map(int,(S/'lab/seeds_f.txt').read_text().split()))

def check_zip():
    z=S/'Snowmen.zip'; digest=sha(z.read_bytes()); assert z.stat().st_size>0
    for p in (RUN/'submission.sha256',S/'Snowmen.zip.sha256'):
        assert p.read_text().split()==[digest,z.name]
    with zipfile.ZipFile(z) as f:
        assert f.testzip() is None
        meta=json.loads(f.read('winter.json'))
        assert meta['format']=='winter-project-v2' and meta['task']=='snowmen'
        assert meta['entry']=='agent.py:run' and meta['mode']=='async'
        assert meta['cameras']==['wrist','shoulder_down','left','right']
        assert sorted(f.namelist())==sorted(['winter.json',*meta['files']])
        for name,h in meta['files'].items():
            v=f.read(name); assert sha(v)==h and v==(S/'project'/name).read_bytes()
            for k in ids:
                p=RUN/str(k)/'project'/name
                if p.parent.parent.joinpath('summary.json').exists():assert v==p.read_bytes()
    return digest,meta

def audit(seed,h):
    p=RUN/str(seed); z=json.loads((p/'summary.json').read_bytes());d=json.loads((p/'0/result.json').read_bytes())
    assert z['backend']=='isaac' and z['ranked'] is False and z['task']=='snowmen' and z['sha256']==h
    assert len(z['episodes'])==1 and all(d[k]==v for k,v in z['episodes'][0].items())
    assert d['mode']=='snowmen' and d['seed']==seed and 0<=d['stop_tick']<=52500
    assert d['score']==len(set(d['counted']))==sum(d['points_by_object'].values())
    assert d['maximum']==ids.index(seed)+1 and d['success']==(d['score']==d['maximum'])
    stop=d['stop_tick']/125; cs=d['commands']; post=stop+2
    active={}; periods=[]; prev=0
    for tick,evt,k in d['events_500hz']:
        assert tick>=prev and evt in ('joined','lost'); prev=tick
        if evt=='joined':
            assert k not in active; active[k]=tick/500
        else:
            periods.append([k,active.pop(k),tick/500,False])
    for key,t in active.items():
        periods.append([key,t,max(post,t),key in d['counted']])
    # Judge freezes a particular tuple of pieces at stop and can only lose points.
    assert {k:v for k,v in active.items() if v<=stop}==d['completed_s']
    assert set(d['counted'])==set(d['completed_s'])
    assert len(d['aligned'])==len(set(d['aligned'])) and set(d['aligned']) <= set(d['counted'])
    assert d['alignment_fraction']==(len(d['aligned'])/d['score'] if d['score'] else None)
    assert d['outcome']==('complete' if d['success'] else 'partial' if d['score'] else 'empty')
    assert set(d['reasons']).isdisjoint(d['counted']) and len(d['reasons'])+d['score']==d['maximum']
    assert len({c['id'] for c in cs})==len(cs)
    assert d['score_time_s']==max(d['completed_s'].values(),default=420)
    prev=0;arm=jaw=0.; cmd=[]
    for a in cs:
        start=a['start']; end=a.get('end',start); assert 0<=start<=end<=stop+1e-6 and start>=prev-1e-6
        prev=end;tag='arm' if 'ticks' in a else 'gripper' if a['status']=='succeeded' else 'other'
        if tag=='arm':arm+=end-start
        elif tag=='gripper':jaw+=end-start
        cmd.append([round(start,3),round(end,3),tag,a['status'],a['reason']])
    by=Counter(a['status'] for a in cs); contacts=sum(a['reason']=='contact' for a in cs)
    lost=set(e[2] for e in d['events_500hz'] if e[1]=='joined')-set(d['counted'])
    turns={k:sum(1 for t,e,j in d['events_500hz'] if j==k and e=='lost') for k in sorted(d['counted'])}
    brief={k:d[k] for k in ('seed','score','maximum','score_time_s','status','outcome')}
    brief.update(stop_s=stop,commands=len(cs),succeeded=by['succeeded'],contacts=contacts,aligned=len(d['aligned']),
          arm_s=round(arm,3),gripper_s=round(jaw,3),between_s=round(stop-arm-jaw,3),lost_bases=len(lost),breaks=sum(turns.values()))
    return dict(**brief,completed_s=d['completed_s'],lost=sorted(lost),counts=by,reasons=d['reasons'],breaks_by_counted=turns,
               timeline=cmd,intervals=periods,source='runs/submission/'+str(seed)+'/0/result.json',result_sha256=sha((p/'0/result.json').read_bytes()))

def read(partial=False):
    digest,meta=check_zip(); data=[]
    for seed in ids:
        if not (RUN/str(seed)/'summary.json').exists() and partial:continue
        data.append(audit(seed,digest))
    assert len(data)==len(ids) or partial
    return dict(task=meta['task'],backend='isaac',ranked=False,sha256=digest,limit_s=420,preselected=ids,results=data)

if __name__=='__main__':
    a=read('--partial' in sys.argv); data=a['results']
    print('sha256',a['sha256']);print('score',sum(d['score'] for d in data),'/',sum(d['maximum'] for d in data),'commands',sum(d['commands'] for d in data))
    if not data: sys.exit(0)
    cols=list(data[0]);cols=cols[:cols.index('completed_s')]
    for d in data:print(*(d[k] for k in cols),d['completed_s'],d['reasons'])
    if len(data)==len(ids):
        (OUT/'audit.json').write_text(json.dumps(a,ensure_ascii=False,indent=2)+'\n')
        with (OUT/'results.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow([*cols,'completed_s','reasons','sha256','source','result_sha256']);
            for d in data:w.writerow([*[d[k] for k in cols],json.dumps(d['completed_s']),json.dumps(d['reasons']),a['sha256'],d['source'],d['result_sha256']])
