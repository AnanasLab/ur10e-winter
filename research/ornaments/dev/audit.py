"""Read completed dispatch runs, never feed measurements to the project."""
import collections, csv, hashlib, json, sys, zipfile
from pathlib import Path
import numpy as np
import duration
from motion import TABLE
from hang import INSPECT


def load(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify(archive,source='code'):
    with zipfile.ZipFile(archive) as z:
        m=json.loads(z.read('winter.json'))
        assert m['task']=='ornaments' and m['entry']=='agent.py:policy' and m['mode']=='policy'
        assert m['cameras']==['wrist','shoulder_down','left','right']
        assert set(z.namelist()) == set(m['files'])|{'winter.json'}
        assert set(m['files']) == {p.name for p in Path(source).glob('*.py')}
        assert z.testzip() is None
        for f in m['files']:
            assert z.read(f)==(Path(source)/f).read_bytes()
    return digest(archive)


def audit(p, sha=None):
    p=Path(p);base=p/'0'; m=load(base/'manifest.json'); r=load(base/'result.json');s=load(p/'summary.json')
    assert sha is None or s['sha256']==sha
    assert m['engine']==s['backend']=='isaac' and m['mode']==s['task']=='ornaments'
    assert len(s['episodes'])==1 and s['episodes'][0]['seed']==r['seed']==m['seed']
    assert r['score']==s['episodes'][0]['score']==sum(r['points_by_object'].values())
    assert r['maximum']==s['episodes'][0]['maximum']
    assert m['limit_s']==420 and m['timeout_s']==.25 and m['hz']==125 and m['physics_hz']==500
    assert m['cameras']==['wrist','shoulder_down','left','right'] and m['camera_hz']==m['policy_hz']==15
    assert m['camera_delay_ticks']==11 and m['profile']=='ornaments-floor-v5' and not s['ranked']
    keys=sorted(set(r['counted'])|set(r['reasons']))
    balls=[k for k in keys if k.startswith('ball')]
    assert len(balls)+3==r['maximum']
    diag=r['diagnostics']; stop=r['stop_tick']/125
    reached=collections.defaultdict(list);active={}; dropped=set();durations=collections.defaultdict(list)
    t0=r['stop_tick']*4
    for t,tag,k in r['events_500hz']:
        if tag=='joined':
            reached[k].append(t);active[k]=t
        elif tag=='lost':
            durations[k].append(t-active.pop(k))
            if t>t0:dropped.add(k)
        else: raise ValueError(tag)
    for k,j in active.items(): durations[k].append(t0+1000-j)
    frozen={k:j/500 for k,j in active.items() if j<=t0}
    if r['status']=='finished': assert frozen==r['completed_s']
    pads={'left_inner_finger_pad','right_inner_finger_pad'}
    up={k:0 for k in balls};touched=collections.Counter();inspect=collections.Counter();hold=collections.Counter();snap={};lifted=set()
    tn=TABLE[:3,2];th=tn@TABLE[:3,3]
    with (base/'steps.jsonl').open() as f:
        for line in f:
            step=json.loads(line)
            if step['tick']==1:
                for k in balls:
                    P=step['objects'][k]['pose'];snap[k]=sum(T[3]*a for T,a in zip(P,tn))-th
            if step['tick']>r['stop_tick']:break
            pinched=collections.defaultdict(set)
            for a,b in step['contacts']:
                if a in pads and b in up:pinched[b].add(a)
                if b in pads and a in up:pinched[a].add(b)
            for k,contacts in pinched.items():
                touched[k]+=1
                if contacts!=pads:continue
                P=step['objects'][k]['pose'];height=sum(T[3]*a for T,a in zip(P,tn))-th
                up[k]=max(up[k],height-snap[k]);hold[k]+=1
                if up[k]>.050:lifted.add(k)
                if np.max(abs(step['q']-INSPECT))<.003:inspect[k]+=1
    rows=[]
    for k in balls:
        counted=k in r['counted']
        if counted: why='counted'
        elif k in reached: why='interrupted'
        elif k in lifted: why='no_joint'
        else:why='no_lift'
        rows.append(dict(seed=r['seed'],ball=k,stage=why,reason=';'.join(r['reasons'].get(k,[])),pad_ticks=touched[k],pinched_ticks=hold[k],peak_held_lift_mm=round(up[k]*1000,1),inspection_ticks=inspect[k],joins=len(reached[k]),longest_contact_s=max(durations[k],default=0)/500,break_in_final_2s=int(k in dropped),counted_from_s=r['completed_s'].get(k)))
    stages=collections.Counter(x['stage'] for x in rows)
    extra=duration.estimate(p)
    decisions=[json.loads(line) for line in (base/'decisions.jsonl').open()];end=decisions[-1] if decisions else {}
    age=[1000*x['obs']['image_age'] for x in decisions if x.get('obs',{}).get('image_age') is not None]
    rejected=collections.Counter(d['rejected'] for d in decisions if 'rejected' in d)
    all_ms=[1000*d['elapsed_s'] for d in decisions if 'elapsed_s' in d]
    contacts=load(base/'contacts.json')
    unexpected=[c['pair'] for c in contacts if not c['allowed']]
    assert len(unexpected)==r['unwanted_contacts']
    wires=sum(any(k.startswith('lead_') for k in pair) for pair in unexpected)
    others=collections.Counter('/'.join(p) for p in unexpected if not any(k.startswith('lead_') for k in p))
    report=dict(seed=r['seed'],status=r['status'],score=r['score'],maximum=r['maximum'],outcome=r['outcome'],star=int('star' in r['counted']),balls=stages['counted'],total_balls=len(balls),no_lift=stages['no_lift'],no_joint=stages['no_joint'],interrupted=stages['interrupted'],score_time_s=r['score_time_s'],stop_s=round(stop,3),wall_s=round(diag['wall_s'],2),policy_p99_ms=round(diag['policy_ms'][1],2),policy_max_ms=round(diag['policy_ms'][2],2),missed=diag['missed_deadlines'],blocked=diag['controller_blocks'],unwanted=r['unwanted_contacts'],decisions=diag['decisions'],rejected=sum(rejected.values()),timeouts=rejected['timeout'],
                elapsed_p99_ms=round(float(np.percentile(all_ms,99)),2),elapsed_max_ms=round(max(all_ms),2),
                wire_contacts=wires,other_unwanted_pairs=';'.join(f'{k}:{v}' for k,v in others.most_common()),image_age_p99_ms=round(float(np.percentile(age,99)),1) if age else None,final_width_mm=round(1000*end['obs']['gripper_width'],2) if end else None,**extra)
    return report,rows


def write(path,rows):
    with path.open('w',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)


def collect(seeds,archive='ornaments.zip',prefix='trial',source='code',dst='report'):
    sha=verify(archive,source);allruns=[];allballs=[]
    for seed in seeds:
        summary,balls=audit(f'runs/{prefix}-{seed}',sha)
        assert summary['seed']==seed
        print(summary,flush=True);allruns.append(summary);allballs.extend(balls)
    dst=Path(dst);dst.mkdir(exist_ok=True,parents=True)
    write(dst/'episodes.csv',allruns);write(dst/'balls.csv',allballs)
    print('sha256',sha,'ball outcomes',collections.Counter(x['stage'] for x in allballs))
    return allruns,allballs

if __name__=='__main__':
    if len(sys.argv)>1:
        for p in sys.argv[1:]:print(audit(p))
    else:print('Use ./py dev/evaluation.py release to rebuild the report from all official episodes.')
