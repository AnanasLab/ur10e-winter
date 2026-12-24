"""Numerical check of approach clearance using recorded joint poses only."""
from low_carry import route, json, np, INV, Path, INSPECT, fk,Z,offset
from motion import ik,safe,valid,blocked


def calc(seed):
    p=Path(f'runs/final-{seed}/0'); rr=route(seed); rr=[r for r in rr if len(r['points'])==6];j=0; row=None
    # Include partial carry towards front bottom, terminated by width check.
    raw=list(map(json.loads,(p/'decisions.jsonl').open()));n=0
    for s in raw:
        c=s.get('command',{});
        if 'accepted' in s and 'q_target' in c:
            q=np.array(c['q_target'])
            if max(abs(q-INSPECT))<.001:n=s['accepted']
            elif n and all(abs(x['start']-s['accepted'])>0 for x in rr) and not any(x['release']>s['accepted'] for x in rr) and c['gripper_width']==0:
                pts=[q];break
            else:n=-2
    for r in rr:
        C=fk(r['points'])[0]; w=r['width'];g=offset(w)+Z*.017
        cen=C[:,:,3]+C[:,:,:3]@g
        if cen[-1,2]>.115:continue
        yield r['start'],w,r['points']


def test(q,w,heights):
    T=fk(q)[0];g=offset(w)+Z*.017
    pts=T[:,:,3].copy();pts[:len(heights),2]+=np.array(heights)/1000
    arm=ik(pts,T[:,:,:3]); new=arm.tolist(); ok=safe([INSPECT,*arm],[w]*(len(q)+1));
    if not ok:print('invalid',heights,[blocked(a,w,b,w) if valid(a) and valid(b) else 'limit' for a,b in zip([INSPECT,*arm],arm)]);return
    U=np.concatenate([np.linspace(u,v,33) for u,v in zip([INSPECT,*arm],arm)]);A=fk(U)[0];cent=A[:,:,3]+A[:,:,:3]@g
    # Swept pad tips model; balls close to the estimated lane move in between exposures.
    def clearance(near):
        c=cent;dx=np.linalg.norm(c-np.array(near),axis=1)-w/2-.045;bot=c-0.017*A[:,:,2];s=[]
        for k in (-1,1):
            for d in (-.02,0,.02,.04):s.append(np.linalg.norm(bot+(w/2+.006)*k*A[:,:,0]-d*A[:,:,2]-near,axis=1)-.045-.014)
        return round(min(dx)*1000),round(np.min(s)*1000)
    print('H',heights,'width',round(w*1000), 'ball/finger mm', [clearance(near) for near in [[.107,-.045,.045],[.07,-.04,.045],[.063,0,.045],[.055,.097,.045],[.105,.091,.045]]], 'max out',[np.round(np.max(np.abs(a-b)),2).item() for a,b in zip([INSPECT,*arm[:2]],arm)])

if __name__=='__main__':
    for r in calc(511):
        for h in [[0,0],[90,30],[105,56],[105,66,21],[127,65,21]]:test(r[2],r[1],h)
