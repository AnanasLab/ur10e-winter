from pathlib import Path
p=Path('code/hang.py')
s=Path('dev/fir/hang.py').read_text().replace('np.linspace(.225,.494,12)','np.linspace(.286,.501,13)').replace('-.31*abs(q[0]-.362)','-.34*abs(q[0]-.39)')
s=s[:s.index('def contact')]+'''def bearing(cup,top):
    x,y,_=cup-top
    return (np.rad2deg(np.arctan2(y,x))+30)%360-30


def candidates(cups,top,w,far):
    for cup,confidence in cups:
        phi=bearing(cup,top)
        if far!=(phi>73):continue
        # Place behind a neighbour before closing off its approach lane.
        outer=phi>155
        low=cup[2]<.18 and phi>50
        if outer and cup[2]<.35 and w>.075:continue
        if low: angles=[4,2,0,-2,-4]
        elif outer: angles=[100,98,96,94,92,90]
        else: angles=range(94,117,4) if far else range(6,39,4)
        for yaw in angles:
            for b in [69,65,73,61,77,57]:
                c=abs(b-69)*.045-min(confidence,2)*.20-1.42*cup[2]
                c+=abs(phi-yaw)*.009+abs(yaw-(102 if far else 18))*.025
                if confidence>0 and (outer or low): c-=2.2
                yield c,*cup,yaw,b,24. if outer else 0.,float(low)


def contact(q0,cups,top,w,eye):
    # Batch IK before calling the more expensive continuous guard.
    v=w+.025
    far=bearing(cups[0][0],top)>73
    via=[EAST,NORTH] if far else []
    if far and (not safe([q0,*via],[w]*3) or not safe([*via[::-1],rest],[v]*3)):return
    yield q0,0
    rows=list(candidates(cups,top,w,far))
    if not rows:return
    cost,x,y,z,yaw,b,skew,low=np.array(rows).T
    beta=np.deg2rad(b)[:,None];u=direction(np.deg2rad(yaw))
    d=direction(np.deg2rad(yaw+skew))
    R=grasp(-np.cross(Z,u),-np.cos(beta)*Z-np.sin(beta)*u)
    pts=np.stack([x,y,z],1);end=pts-R@eye-Z*.00075
    Q=ik(np.vstack([end,end+d*.125]),np.vstack([R,R])).reshape(2,-1,6)
    good=valid(Q).all(0)&(np.max(abs(Q[0]-Q[1]),1)<2.2)
    cost+=np.max(abs(Q[1]-(NORTH if far else q0)),axis=1)*.34
    started=time.monotonic()
    for i in np.argsort(cost):
        if not good[i]:continue
        if time.monotonic()-started>.048:
            yield q0,0
            started=time.monotonic()
        bridge=[rest] if low[i] else via
        start=bridge[-1] if bridge else q0
        back=bridge[-1] if bridge else rest
        q,h=Q[:,i]
        if blocked(q,w,q,v) or blocked(h,v,q,v):continue
        if blocked(start,w,h,w) or blocked(h,v,back,v):continue
        if low[i] and blocked(q0,w,rest,w):continue
        path=dock(start,end[i],u[i],d[i],R[i],w)
        if path is not None:return pts[i],bridge,path


def dock(q0,dest,u,d,R,w):
    # Clear the sphere axially before veering away from an occupied lane.
    dist=np.array([.125,.064,.027,.006,0,0,.012,.05,.09,.125])[:,None]
    shift=np.clip((dist-.045)/.080,0,1)*.125
    z=np.array([0,-.008,-.009,-.008,-.005,0,-.002,-.004,-.003,0])[:,None]
    q=ik(dest+dist*u+shift*(d-u)+z*Z,R);v=w+.025
    path=[*q[:6],*q[5:]]
    if safe([q0,*path],[w]*7+[v]*5):return path
'''
p.write_text(s)
p=Path('code/magnets.py');s=Path('dev/fir/magnets.py').read_text();s=s.replace('75<angle<148 and pt[2]>.18','(angle>75 or angle< -150) and pt[2]>.18').replace('angle>60 or (pt[2]<.18 and angle>50)','angle>62').replace('if ss.sum()>.62:', 'if ss.sum()>(.48 if angle< -150 else .62):');p.write_text(s)
p=Path('code/agent.py');s=Path('dev/fir/agent.py').read_text();s=s.replace('if not bridge:yield from self.go(rest,w+.025)','if not bridge:yield from self.go(rest,w+.025)\n        far=self.side is not None').replace("'check',bool(bridge)","'check',far").replace('if bridge:yield from self.go(rest,.075)','if far:yield from self.go(rest,.075)');s=s.replace('            self.missed.append(self.cup)\n            self.cups.append((self.cup,-1.5))','''            # A cup may have flipped over or a ball may be occluded. Do
            # not send the next ball to the old coordinates blindly.
            self.missed.append(self.cup)
            if max(self.scores)<.18:
                views=yield from self.fresh(.25)
                for p,s in sockets(views,self.top,far):
                    if np.linalg.norm(p-self.cup)<.006:self.cups.append((p,-2.))''').replace('        held=min(scores)>.31','        self.scores=scores\n        held=min(scores)>.31')
p.write_text(s)
