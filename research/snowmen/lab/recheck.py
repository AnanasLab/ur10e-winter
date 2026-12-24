"""Re-estimate insertion after retreat on the recorded development releases.
B/C/D used zero twist at insertion. All predictions here use the logged rounded planned
position and yaw, not the label of the upper part. Match records using the separate
count of observer frames (including stale observations), and validate against pin-in-bore and judge events.
"""
from vis import *
import re,json,collections
from agent import seated
C=collections.Counter

def seats(tag):
    lines=Path(S,'runs',tag+'.log').read_text().splitlines();i=0
    for j,line in enumerate(lines):
        if line.startswith('SCENE'):
            seed=line.split()[1];d=Path(S,'runs',tag,seed);t=-1
            labels=[dict(np.load(x)) for x in sorted(d.glob('*/label.npz'),key=lambda p:int(p.parent.name))]
            pos=np.array([x['p'][:,:3,3] for x in labels])*1000
            res=json.loads((d/'result.json').read_text());continue
        if line.startswith('debug '):
            t+=1
        if line.startswith('RESULT '):
            # one final logged snapshot belongs only to diagnostics
            assert t==len(labels), (tag,seed,t,len(labels))
        if line.startswith('move '):
            # trial.py records 3 extra diagnostic poses per grasp, plus one during
            # the loaded transfer; none of those is sent as a fresh camera observation.
            held=True
            for row in lines[j+1:]:
                if row.startswith(('move ','scan ','RESULT ')):break
                if row.startswith('no grip'):held=False
            t-=4 if held else 3
            mat=re.search(r'move (\w+)\(\[([^]]+)\] θ(\d+) φ(-?\d+) .* -> \[([^]]+)\]',line)
            if not mat:raise ValueError(line)
            f,src,theta,yaw,goal=mat.groups();goal=np.fromstring(goal,sep=' ');src=np.fromstring(src,sep=' ')
            group=[];preds=[];refs=[];idx0=None
        elif line.startswith('seat '):
            assert float(theta)==0
            prev=lines[j-1];assert prev.startswith('debug ')
            time=float(prev.split()[1]);ref=np.array([list(map(float,x.split()[1].split(':')[0].split(','))) for x in re.sub('^debug +[.0-9]+ +[.0-9]+ ','',prev).split(' | ') if x])
            assert np.max(abs(pos[t]-ref))<.051, (tag,seed,t)
            key=tag+'/'+seed+'/'+str(t)
            # This far into a release the camera observes the assembly from home.
            cams,_=load(key)
            c=np.r_[goal[:2],HEIGHT[f]+(44 if f=='scarf' else 86)]
            fit=check(cams,f,c,rz(int(yaw)*DEG))
            preds.append(fit)
            # Associate the same picked part with its *preceding* observed location.
            lab=labels[t];form=lab['forms'];p=lab['p'];a=p[:,:3,3]*1000;r=p[:,:3,:3];h=np.array([HEIGHT[z] for z in form])
            if idx0 is None:
                before=labels[t-1]['p']; centers=before[:,:3,3]*1000+before[:,:3,2]*h[:,None]
                idx0=np.argmin(np.linalg.norm(centers-src,axis=1));dist0=np.linalg.norm(centers[idx0]-src);assert dist0<17
                if dist0>17 or form[idx0]!=f:print('check ID',key,dist0,f,form[idx0])
            low='base' if f=='scarf' else 'scarf'
            m=np.argmin(np.linalg.norm(a[:,:2]-goal[:2],axis=1)+10000*(form!=low))
            z=(44 if low=='base' else 42)+10
            local=r[idx0].T@(a[m]+z*r[m,:,2]-a[idx0])
            inside=bool(0<local[2]<11 and np.linalg.norm(local[:2])<=4.65 and a[idx0,2]>a[m,2] and r[idx0,2,2]>0)
            # Did a complete head assembly have active contact at this time?
            b=np.argmin(np.linalg.norm(a[:,:2]-goal[:2],axis=1)+10000*(form!='base'))
            idb='base'+str(b//3);active=False
            for step,event,k in res['events_500hz']:
                if k==idb and step/500<=time+.004:active=event=='joined'
            group.append(key);refs.append((inside,active,idb,float(np.linalg.norm(local[:2])),float(local[2])))
            if not next(row for row in lines[j+1:] if not row.startswith('debug ')).startswith('seat '):
                valid=[d[0] for d in preds if seated(d)]
                accept=any(np.linalg.norm(a-b)<2.8 for a,b in zip(valid,valid[1:]))
                prior=not lines[j+1].startswith('not seated')
                ok,joined,idb,dh,dz=refs[-1]
                head=f!='scarf'; fin=idb in res['counted']; code=lambda y: ('T' if y==accept else 'F')+('P' if accept else 'N')
                yield dict(first=group[0],last=group[-1],frames=group,time=time,kind=f,true_kind=str(form[idx0]),old=prior,seen=accept,pin=ok,head=head,judge=joined if head else None,final=fin if head else None,base=idb,geom=code(ok),event=code(joined) if head else None,rho=round(dh,3),depth=round(dz,3),d=[None if d is None else [round(float(np.linalg.norm(d[0])),2),round(float(d[1]),2)] for d in preds])

if __name__=='__main__':
    out=[]
    for tag in 'bcd':
        z=list(seats(tag));out+=z
        print(tag,'seats',len(z),'pin',dict(C(x['geom'] for x in z)),'heads/active',dict(C(x['event'] for x in z if x['head'])))
    print('all',len(out),'pin',dict(C(x['geom'] for x in out)),'heads/active',dict(C(x['event'] for x in out if x['head'])))
    for x in out:
        if not x['seen'] or not x['old'] or not x['pin'] or x['head'] and (not x['judge'] or not x['final']):print(x)
    Path(S,'evidence','seats.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
