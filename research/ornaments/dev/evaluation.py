"""Reproducible summary of *completed* Isaac evaluations only, offline."""
from pathlib import Path
import sys, json, statistics, itertools, collections
import numpy as np
import audit, carries
from magnets import sites
from motion import INV


def installations(folder):
    m=audit.load(folder/'0/manifest.json')
    actual={x['name']:INV@x['pose'] for x in m['objects']}
    locs=np.array(list(sites(actual['fir'][:3,3])))
    cups={k:p[:3,3] for k,p in actual.items() if k.startswith('noel')}
    slots={k:int(np.argmin(np.linalg.norm(locs-p,axis=1))) for k,p in cups.items()}
    assert len(set(slots.values()))==len(cups)
    front=sum(s in (0,1,2,7,8,12,13) for s in slots.values())
    rear=sum(s in (9,10,11,14,15) for s in slots.values())
    excluded=len(slots)-front-rear
    return dict(front_slots=front,far_slots=rear,excluded_slots=excluded,
                slot_ids=';'.join(map(str,sorted(slots.values()))))


def combine(series,ids,save=True):
    from series_ids import sets
    prefix,_,dst,source,fname=sets[series]
    sha=audit.verify(fname,source)
    dst.mkdir(exist_ok=True,parents=True)
    episodes=[]; toys=[]; actions=[]; lifts=[]
    for i in ids:
        folder=Path(f'runs/{prefix}-{i}')
        summary,balls=audit.audit(folder,sha)
        assert summary['seed']==i
        summary.update(installations(folder)); episodes.append(summary); toys.extend(balls)
        moves,intervals=carries.measure(i,prefix)
        actions.extend(moves);lifts.extend(intervals)
        print(json.dumps(summary,ensure_ascii=False),flush=True)
    def total(s):return sum(r[s] for r in episodes)
    print('sha',sha,'scores',total('score'),total('maximum'),'stars',total('star'),'balls',total('balls'),total('total_balls'),'outcomes',collections.Counter(r['stage'] for r in toys))
    print('open',collections.Counter(r['place'] for r in actions),'shifts>5mm with contact',[(x['seed'],x['ball'],x['pole_delta_mm'],x['axis_delta_deg'],x['width_delta_mm'],x['counted_at_finish']) for x in actions if x['pole_delta_mm']>5 and x['still_pinched']])
    if save:
        for name,rows in [('episodes',episodes),('balls',toys),('carries',actions)]:
            if rows:audit.write(dst/(name+'.csv'),rows)
        Path('dev/lifts-'+prefix+'.json').write_text(json.dumps(lifts))
    return episodes,toys,actions

if __name__=='__main__':
    series=sys.argv[1] if len(sys.argv)>1 else 'release'
    from series_ids import sets
    seeds=[int(x) for x in sys.argv[2:]] or sets[series].seeds
    combine(series,seeds,save=len(sys.argv)<=2)
