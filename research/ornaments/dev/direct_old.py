from agent import *
from spheres import *
from magnets import *
from hang import *

class Ball(Player):
    def play(self):
        self.phase="observe"; views=cameras(self.o);top=crown(views); yield rest,.075
        cups=sockets(views,top);star,_=find_star(views);yield rest,.075
        snaps=[]; start=views[0].time
        while True:
            ev=[]
            for c in views:
                m=evidence(c)
                if m is not None:ev.append(m)
            yield rest,.075
            snaps.append([p for p,s in spheres(ev,.53)])
            if views[0].time-start>3.32:break
            while self.o["time"]-views[0].time<.47:yield rest,.075
            views=cameras(self.o)
        print("snaps",len(snaps),[len(s) for s in snaps],"cups",np.round([c for c,s in cups],3).tolist(),flush=True)
        yield rest,.075
        for pt in sorted(snaps[-1],key=lambda p:-p[1]):
            if pt[1]<-.015:continue
            ps=[q for snap in snaps for q in snap if pt[2]==q[2] and abs(pt[0]-q[0])<.08 and abs(pt[1]-q[1])<.023]
            if len(ps)<3:continue
            p=(np.max(ps,0)+np.min(ps,0))/2;span=np.ptp(ps,axis=0)[0]/2
            others=[q for q in snaps[-1] if q is not pt]+[star]
            aa,ss,_=pole(views,pt)
            a=AZ if span>.004 or ss<.1 else aa
            print("try",np.round(p,3),round(span,3),round(np.rad2deg(a)),round(clearance(p,others,direction(a)),2))
            if clearance(p,others,direction(a))<.015: continue
            route=coupled(rest,p,a,top,cups,span);yield rest,.075
            if route is None:continue
            self.cup,self.beta,d,R,g,v,approach=route
            self.p=p;self.a=a;self.w=w=2*p[2];self.site=self.cup;self.az=a
            path=[(q,v) for q in approach]+[(q,0) for q in approach[::-1]]
            for i,(q,h) in enumerate(path):
                self.phase=f"lift{i}";
                if not (yield from self.go(q,h,i>4)): return
                if i>=4 and abs(self.o["gripper_width"]-w)>.004:return
            self.phase="scan";views=yield from self.fresh()
            self.phase="seen";yield approach[0],0
            path=dock(approach[0],self.cup,d,R,g,w)
            if path is not None:
                for i,(q,h) in enumerate(path):
                    self.phase=f"dock{i}"
                    if not (yield from self.go(np.asarray(q),0 if i<6 else h,i<6)):return
                self.phase="check";yield from self.fresh()
            return
