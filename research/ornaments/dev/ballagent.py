from agent import *
from spheres import *
from magnets import *
from hang import *

class Ball(Player):
    def scan(self):
        self.phase="observe"; views=yield from self.fresh();snaps=[]; start=views[0].time
        while True:
            ev=[]
            for c in views:
                m=evidence(c)
                if m is not None:ev.append(m)
            yield rest,.075
            snaps.append([p for p,s in spheres(ev,.52)])
            if views[0].time-start>3.32:break
            while self.o["time"]-views[0].time<.47:yield rest,.075
            views=cameras(self.o)
        estimates=[];yield rest,.075
        for pt in snaps[-1]:
            ps=[q for snap in snaps for q in snap if pt[2]==q[2] and abs(pt[0]-q[0])<.075 and abs(pt[1]-q[1])<.028]
            if len(ps)<3:continue
            p=(np.max(ps,0)+np.min(ps,0))/2;span=np.ptp(ps,axis=0)[0]/2
            aa,ss,_=pole(views,pt)
            a=AZ if span>.004 or ss<.1 else aa
            estimates.append((p,span,a))
        print("snaps",len(snaps),[len(s) for s in snaps],"tracks",np.round([[*p,s,np.rad2deg(a)] for p,s,a in estimates],3).tolist(),flush=True)
        yield rest,.075
        return estimates

    def play(self):
        views=cameras(self.o);top=crown(views); yield rest,.075
        cups=sockets(views,top);star,_=find_star(views);yield rest,.075
        tracks=yield from self.scan();target=None
        for p,s,a in sorted(tracks,key=lambda t:t[0][2]+t[1]):
            others=[q for q,_,_ in tracks if q is not p]+[star]
            if clearance(p,others)<.018 or p[1]<-.166:continue
            put=station(p,others)
            if clearance(put,others,direction(AZ))<.037:continue
            plan=grab(rest,p,AZ,s,True);yield rest,.075
            if not plan:continue
            u,v,g,b=plan;w=2*p[2]
            second=grab(u[0],put+.00045*Z,AZ,.006,True)
            if second is None:continue
            self.p=p;self.a=AZ;self.w=w;self.site=put;self.az=AZ
            h=second[0];path=[*u,*u[::-1],*h,*h[::-1]]
            for i,q in enumerate(path):
                self.phase=f"lift{i}"
                if not (yield from self.go(q,v if i<4 else 0 if i<12 else w+.022,4<i<12)): return
                if 4<=i<12 and abs(self.o["gripper_width"]-w)>.004:return
            if not (yield from self.go(rest,.075)):return
            target=put;break
        if target is None:print("no stage");return
        tracks=yield from self.scan()
        for p,s,a in sorted(tracks,key=lambda t:np.linalg.norm(t[0]-target)):
            if abs(p[2]-target[2])>.002 or np.linalg.norm(p-target)>.09:continue
            plan=grab(rest,p,a,s);yield rest,.075
            if not plan:print("no tilt");continue
            u,v,g,b=plan;self.beta=b;self.p=p;self.a=a;eye=cap(w,b,g)
            for i,q in enumerate([*u,*u[::-1]]):
                self.phase=f"take{i}"
                if not (yield from self.go(q,v if i<4 else 0,i>4)): return
                if i>=4 and abs(self.o["gripper_width"]-w)>.004:return
            self.phase="scan";views=yield from self.fresh()
            route=contact(u[0],cups,top,w,eye)
            self.cup=route[0] if route else np.zeros(3)
            self.phase="seen";yield u[0],0
            if not route:print("no dock");return
            cup,d,R=route;path=dock(u[0],cup,d,R,eye,w)
            if path is not None:
                for i,q in enumerate(path):
                    self.phase=f"dock{i}"
                    if not (yield from self.go(q,0 if i<6 else w+.025,i<6)):return
                self.phase="check";yield from self.fresh()
            return
