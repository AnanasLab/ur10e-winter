"""Offline analysis of motion in completed Isaac dispatches."""
from pathlib import Path
import sys,json,numpy as np
from collections import Counter
from motion import fk,INV,rest,offset,Z
from hang import INSPECT

def route(seed):
    p=Path(f'runs/final-{seed}/0');prev=None;t0=0;data=[];rows=[];qpre=rest;armed=False
    for s in map(json.loads,(p/'decisions.jsonl').open()):
        c=s.get('command',{})
        if 'accepted' not in s or 'gripper_width' not in c:continue
        w=c['gripper_width']; q=np.array(c['q_target']); d=max(abs(q-qpre)); tick=s['accepted']
        if np.max(abs(q-INSPECT))<.001:armed=True
        if d>.001:
            if armed and np.max(abs(qpre-INSPECT))<.001:
                rows.append(dict(start=tick, width=round(s['obs']['gripper_width']/.005)*.005,points=[]))
            if len(rows) and armed and w==0 and np.max(abs(q-INSPECT))>.001:rows[-1]['points'].append(q)
            qpre=q
        if prev==0 and w>.02 and armed:
            rows[-1]['release']=tick; armed=False
        prev=w
    return [r for r in rows if 'release' in r]


def check(seed):
    p=Path(f'runs/final-{seed}/0'); arr=route(seed); cs=json.loads((p/'contacts.json').read_bytes());
    ticks={x['tick']:x for x in cs};jobs={r['start']:r for r in arr}
    for i,line in enumerate((p/'steps.jsonl').open(),1):
        if i not in jobs:continue
        r=jobs[i];s=json.loads(line); w=r['width'];d=w/2;g=offset(w)+Z*.017
        K=[k for k,t in s['objects'].items() if k.startswith('ball')]; ctr=np.array([(INV@np.asarray(s['objects'][k]['pose']))[:3,3] for k in K]);
        k=max(K,key=lambda k:sum(k in pair and any('pad' in a for a in pair) for pair in s['contacts']))
        print('at',i/125,k,'w',round(1000*w),'len',len(r['points']),'origin',np.round(1000*ctr[K.index(k)]).astype(int).tolist());
        qlist=[INSPECT,*r['points']]; pts=fk(qlist)[0]; ends=pts[:,:,3]+pts[:,:,:3]@g
        print('   ends',np.round(ends*1000).astype(int).tolist());
        for j,(q,v) in enumerate(zip(qlist,qlist[1:])):
            if abs(q-v).max()<.3:continue
            Q=q+np.linspace(0,1,101)[:,None]*(v-q);T=fk(Q)[0];c=T[:,:,3]+T[:,:,:3]@g; x,y,z=c.T; low=np.where((x>-.04)&(abs(y)<.34),z,1);a=low.argmin();
            print('   leg',j,'low',np.round(c[a]*1000).astype(int).tolist(),'at',a,'%', 'from',q.round(3).tolist(),'to',v.round(3).tolist());
        print('   hit',sorted(set(tuple(e['pair']) for e in cs if i<e['tick']<=r['release'] and k in e['pair'] and not any('pad' in a for a in e['pair']))));
        if i==max(jobs):break
    print('all unwanted', Counter(tuple(e['pair']) for e in cs if not e['allowed']))
if __name__=='__main__':
    for seed in sys.argv[1:]:check(seed)
