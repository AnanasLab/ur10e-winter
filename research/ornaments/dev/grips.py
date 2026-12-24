from pathlib import Path
p=Path('code/hang.py');s=p.read_text();i=s.index('def grab(');j=s.index('def drop(')
s=s[:i]+'''def finger_space(p,others,d,v,reach):
    # Top view of both fingers from pre-open to closed. A neighbour
    # between the tips is not necessarily in a pad's swept rectangle.
    if not len(others):return True
    dp=np.array(others)-p
    x=abs(dp@np.cross(Z,d)); y=dp@d
    dx=np.maximum(0,np.maximum(p[2]-.002-x,x-v/2-.016))
    dy=np.maximum(0,np.maximum(-.021-y,y-.021-reach))
    return np.all(np.hypot(dx,dy)>np.array(others)[:,2]+.006)


def grab(q0,p,a,span,transfer=False,others=()):
    # Carry upright without rotating the tool, then set the sphere down
    # in the area admitting a second, highly inclined grasp.
    rad=p[2];w=2*rad;v=min(.14,w+max(.029,2*span+.018));g=offset(w)+Z*.017
    b0=180-np.rad2deg(slant(rad))
    if transfer:
        opts=[(a+np.deg2rad(t),b0+k) for t in (0,30,-30,58,-58,86) for k in (0,12,24)]
    else: opts=[(a,b) for b in (73,77,69,81)]
    axis,b=np.array(opts).T
    alpha=np.deg2rad(b0-b)[:,None];d=direction(axis)
    R=grasp((1 if not transfer else -1)*np.cross(Z,d),-np.cos(alpha)*Z-np.sin(alpha)*d)
    pos=(p-R@g)[:,None]+np.array([.155,.052,.018,0])[:,None]*Z
    Q=ik(pos.reshape(-1,3),np.repeat(R,4,0)).reshape(-1,4,6)
    for i in np.flatnonzero(valid(Q).all(1)):
        q=Q[i]
        if abs(q[0,5]-q[-1,5])>.9:continue
        if not finger_space(p,others,d[i],v,.078 if not transfer else .032*abs(np.sin(alpha[i,0]))):continue
        if blocked(q[-1],v,q[-1],w):continue
        if not safe([*q,q[-1],*q[-2::-1]],[v]*4+[w]*4):continue
        if blocked(q0,v,q[0],v):continue
        if not transfer and blocked(q[0],w,INSPECT,w):continue
        return q,v,g,b[i]


'''+s[j:];p.write_text(s)
p=Path('code/agent.py');s=p.read_text().replace('if clearance(p,others,direction(a) if direct else None)<.014:continue','if clearance(p,others)<-.004:continue').replace('s,not direct)','s,not direct,others)');s=s.replace('if .022', 'if .022').replace('                for p,s,a in (yield from self.scan(put)):', '                for p,s,a in (yield from self.scan(put)):').replace('                    self.p=p\n                    plan=grab(rest,p,a if abs(a-AZ)<.28 else AZ,s)','                    self.p=p\n                    plan=grab(rest,p,a if abs(a-AZ)<.28 else AZ,s,others=others)');p.write_text(s)
p=Path('code/spheres.py');s=p.read_text().replace('            out.append((p[i],s[i]))','            p[i,2]=.0025*round(p[i,2]/.0025)\n            out.append((p[i],s[i]))');p.write_text(s)
