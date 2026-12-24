from pathlib import Path
a=Path('code/magnets.py');m=a.read_text().split('def sockets')[0];m=m.replace('    tangent=np.cross(Z,d)\n    axis=np.cross(u,tangent)\n','')
v=Path('dev/refcup.py').read_text();v=v[v.index('def shape'):v.index('if __name__')]
v=v.replace('def locate','def sockets').replace('for i,pt in enumerate(sites(top)):', 'found=[]\n    for pt in sites(top):\n        if pt[0]<top[0]-.01:continue').replace('if ss.sum()>.18:yield i,m-.0046*Z,ss','if ss.sum()>.62:found.append((m-.0043*Z,ss.sum()))\n    return found')
v=v.replace('    n=np.cross(c.o-mid,ax);','    # Contrast of a filled cylinder relative to its immediate exterior.\n    n=np.cross(c.o-mid,ax);')
a.write_text(m+v+'''def in_hand(views,tcp,origin,eye):
    # The visible profile is centred half way along the neck. Fit to all
    # views looking at the pole, rather than averaging 2D centroids.
    R=tcp[:3,:3];ax=eye-origin;ax/=np.linalg.norm(ax);mid=eye-.00394*ax
    p=R@mid+tcp[:3,3];maps=[]
    for c in views:
        if (c.o-p)@(R@ax)<np.linalg.norm(c.o-p)*.06:continue
        v=shape(c,p,R@ax)
        if v is not None:maps.append(v)
    if len(maps)<2:return None
    m,s=fit(maps,mid,tcp,.016,[.0022,.00055],8)
    if np.sum(s>.24)<2 or s.sum()<.91:return None
    return m+.00394*ax
''')
a=Path('code/vision.py');m=a.read_text();m+='''

def occupied(before,after,p,r):
    # Same viewpoint after retreat. Needle occlusion differs a lot between
    # cameras. Require a changed interior relative to an outer annulus.
    best=0.
    for old,c in zip(before,after):
        if (p-c.o)@c.R[:,2]<.1:continue
        uv=c.project(p);pix=c.K[0,0]*r/np.linalg.norm(c.o-p);border=int(pix*1.6)+2
        img,off=c.crop(p,border);b,_=old.crop(p,border)
        if min(img.shape[:2])<border or b.shape!=img.shape:continue
        y,x=np.indices(img.shape[:2]);m=np.hypot(x+off[0]-uv[0],y+off[1]-uv[1])/pix
        if np.count_nonzero(m<.7)<pix**2:continue
        change=np.abs(cv2.blur(img,(3,3)).astype(float)-cv2.blur(b,(3,3))).max(-1)
        df=np.clip((change-15)/26,0,1)
        best=max(best,df[m<.78].mean()-.47*df[(m>1.17)&(m<1.6)].mean())
    return best
'''
a.write_text(m)
a=Path('code/hang.py');m=a.read_text().replace('y=min(.225,.259-rad)','y=min(.207,.254-rad)').replace('np.linspace(.285,.475,8)','np.linspace(.275,.497,9)').replace('b=np.array([180-np.rad2deg(slant(rad))] if vertical else [73,77,69,81,65,85,90,95,101])','b=np.array([180-np.rad2deg(slant(rad))] if vertical else [73,77,69,81])').replace('w+max(.021,2*span+.012)','w+max(.030,2*span+.015)').replace('if np.cos(phi)<.27:','if np.cos(phi)<.27:').replace('if da>54:','if da>46:').replace('abs(yaw-18)*.025','abs(yaw-18)*.025').replace('*.00095','*.00075')
a.write_text(m)
a=Path('code/agent.py');m=a.read_text().replace('import time\n','').replace('crown,Z,direction','crown,Z,direction,occupied').replace('sockets,pole','sockets,pole,in_hand').replace('from motion import blocked','from motion import blocked,fk').replace('        self.failed=[]','        self.failed=[]; self.missed=[]')
m=m.replace('if views[0].time-start>3.32:break','if views[0].time-start>3.05:break').replace('while self.o[\'time\']-views[0].time<.43:', '''while self.o['frames'][views[0].name]['capture']-views[0].time<.26:
                if self.o['time']-views[0].time>1.5:raise Stop
                ''').replace('            p=(np.max(ps,0)+np.min(ps,0))/2;span=np.ptp(ps,axis=0)[0]/2','''            ps=np.array(ps); med=np.median(ps,axis=0)
            ps=ps[(abs(ps[:,1]-med[1])<.018)&(abs(ps[:,0]-med[0])<.051)]
            if len(ps)<3:continue
            p=(np.max(ps,0)+np.min(ps,0))/2;span=np.ptp(ps,axis=0)[0]/2
            p[1]=np.median(ps[:,1])''').replace('                if direct and b<=81:return plan\n                if direct:continue','                if direct:return plan').replace('p[1]<-.205','p[1]<-.226').replace('if clearance(put,others,direction(AZ))<.037:continue','if clearance(put,others,direction(AZ))<.034:continue').replace('                second=grab','                yield rest,.075\n                second=grab')
m=m.replace('''        eye=cap(w,b,g)
        self.phase='seen';yield INSPECT,0
        route=yield from contact(INSPECT,self.cups,self.top,w,eye)''','''        eye=in_hand(views,fk(self.o['q'])[0][0],g,cap(w,b,g))
        self.phase='seen';yield INSPECT,0
        route=None
        if eye is not None and abs(eye[0]-g[0])<.34*(w/2+.008):
            print('adjust mm',np.round((eye-cap(w,b,g))*1000,1).tolist(),flush=True)
            route=yield from contact(INSPECT,self.cups,self.top,w,eye)''')
m=m.replace('''        views=yield from self.fresh(.16)
        self.phase='check';yield rest,.075
        self.cups=[(p,s) for p,s in self.cups if np.linalg.norm(p-self.cup)>.04]
''','''        ok=yield from self.verify(self.cup-(w/2+.008)*Z,w/2,'check')
        self.cups=[(p,s) for p,s in self.cups if np.linalg.norm(p-self.cup)>.04]
        if not ok and all(np.linalg.norm(p-self.cup)>.04 for p in self.missed):
            self.missed.append(self.cup)
            self.cups.append((self.cup,-1.5))

    def verify(self,p,r,phase):
        scores=[]
        for delay in [.14,.45]:
            views=yield from self.fresh(delay)
            scores.append(occupied(self.empty,views,p,r))
        self.phase=phase;yield rest,.075
        held=min(scores)>.31
        print(phase,'stayed' if held else 'uncertain',np.round(scores,2).tolist(),flush=True)
        return held
''').replace('self.top=crown(views);self.cups=sockets(views,self.top)','self.empty=views;self.top=crown(views);self.cups=sockets(views,self.top)').replace('''        yield from self.fresh()
        self.phase='starcheck';yield rest,.075''','''        if not (yield from self.verify(self.top+.108*Z,.052,'starcheck')):return''')
a.write_text(m)
