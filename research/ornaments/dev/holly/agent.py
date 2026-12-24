"""Fir. Closed-loop ornament pick, hand inspection and magnetic docking."""
import numpy as np
from vision import cameras,find_star,crown,Z,direction,occupied
from planner import star_plan,rest
from spheres import evidence,spheres,local
from magnets import sockets,pole,in_hand
from hang import clearance,stations,grab,contact,cap,AZ,INSPECT,drop,EAST,NORTH,correct
from motion import blocked,fk,safe


class Stop(Exception):
    pass


class Player:
    def __init__(self):
        self.step=self.play()
        self.phase='start'
        self.failed=[]; self.missed=[]

    def __call__(self,obs):
        self.o=obs
        try:
            if obs['gripper_width'] is None or obs['motion_blocked']:raise Stop
            return next(self.step)
        except (Stop,StopIteration):
            return {'finish':True}

    def go(self,q,w,held=False):
        t=self.o['time']
        while True:
            yield q,w
            o=self.o
            if held and abs(o['gripper_width']-self.w)>.005:raise Stop
            done=np.max(abs(q-o['q']))<.0009 and np.max(abs(o['dq']))<.002
            if done and (held or (w==0 and o['time']-t>.95) or (w>0 and abs(o['gripper_width']-w)<.0014)):return
            if o['time']-t>6:raise Stop

    def fresh(self,delay=0,hold=None):
        t=self.o['time']+delay
        q=self.o['q'];w=self.o['gripper_width'] if hold is None else hold
        while min(f['capture'] for f in self.o['frames'].values())<t:
            if self.o['time']-t>1.5:raise Stop
            yield q,w
        return cameras(self.o)

    def scan(self,site=None):
        self.phase='observe';views=yield from self.fresh();snaps=[];start=views[0].time;hints=[]
        while True:
            ev=[m for c in views if (m:=evidence(c)) is not None]
            yield rest,.075
            if site is None:
                found=spheres(ev,.79)
                hints.extend(p for p,r in found if p[1]>.08)
                snaps.append([p for p,r in found if r>1.0])
            else:
                p,r=local(ev,site)
                snaps.append([p] if r>.66 else [])
            if views[0].time-start>3.05:break
            while self.o['frames'][views[0].name]['capture']-views[0].time<.26:
                if self.o['time']-views[0].time>1.5:raise Stop
                yield rest,.075
            views=cameras(self.o)
        estimates=[];yield rest,.075
        if site is None:self.hints=hints
        elif sum(bool(x) for x in snaps)*2<len(snaps) or not any(snaps[-2:]):return []
        seeds=[pt for frame in snaps[-4:][::-1] for pt in frame]
        for pt in seeds:
            if any(np.linalg.norm(pt[:2]-p[:2])<p[2]+pt[2]-.008 for p,_,_ in estimates):continue
            ps=[q for snap in snaps for q in snap if pt[2]==q[2] and abs(pt[0]-q[0])<.084 and abs(pt[1]-q[1])<.036]
            if len(ps)<4:continue
            ps=np.array(ps); med=np.median(ps,axis=0)
            ps=ps[(abs(ps[:,1]-med[1])<.018)&(abs(ps[:,0]-med[0])<.051)]
            if len(ps)<4:continue
            p=(np.max(ps,0)+np.min(ps,0))/2;span=np.ptp(ps,axis=0)[0]/2
            p[1]=np.median(ps[:,1])
            if span>.004:aa,ss=AZ,0.
            else:aa,ss,_=pole(views,pt)
            a=AZ if span>.004 or ss<.16 else (aa+np.pi)%(2*np.pi)-np.pi
            estimates.append((p,span,a))
        print('scan',len(snaps),np.round([[*p,s,np.rad2deg(a)] for p,s,a in estimates],3).tolist(),flush=True)
        yield rest,.075
        return estimates

    def select(self,tracks):
        self.phase='plan'
        for direct in [True,False]:
            def failures(p):
                return sum(np.linalg.norm(p-b)<.047 for b in self.failed)
            for p,s,a in sorted(tracks,key=lambda t:t[0][2]+t[1]+failures(t[0])):
                if failures(p)>=(1 if direct else 2):continue
                others=[q for q,_,_ in tracks if q is not p]
                if clearance(p,others)<-.004:continue
                if direct and (p[1]<.091 or abs(a-AZ)>.32):continue
                yield rest,.075
                plan=grab(rest,p,a if direct else AZ,s,not direct,others)
                if not plan:continue
                u,v,g,b=plan;w=2*p[2];self.p=p;self.site=p;self.w=w
                if direct:return plan
                # Low confidence detections still count as obstacles on landing.
                near=others+[q for q in self.hints if np.linalg.norm(p-q)>p[2]+q[2]-.012]
                for put in list(stations(p,near,plan))[:3]:
                    yield rest,.075
                    h=drop(put,w,plan)
                    if h is None:continue
                    yield rest,.075
                    if grab(rest,put,AZ,.013,others=others):break
                else:continue
                self.site=put
                if not (yield from self.lift(plan,'lift',h)):return
                put[2]=self.w/2
                for i,q in enumerate([*h,*h[::-1]],8):
                    self.phase=f'lift{i}'
                    yield from self.go(q,0 if i<12 else w+.025,i<12)
                yield from self.go(rest,.075)
                for p,s,a in (yield from self.scan(put)):
                    yield rest,.075
                    self.p=p
                    plan=grab(rest,p,a if abs(a-AZ)<.28 else AZ,s,others=others)
                    if plan:return plan
                return
        return False

    def lift(self,plan,label,landing=None):
        u,v,g,b=plan
        for i,q in enumerate([*u,*u[::-1]]):
            self.phase=f'{label}{i}'
            yield from self.go(q,v if i<4 else 0,i>4)
            if i==4:
                # Pads compress ~1 mm; adjacent catalogue sizes differ by 5.
                # Change size only for a regrasp, with the pickup and landing
                # tool parallel: an offset from the table then cancels out.
                actual=self.o['gripper_width']+.0011
                size=.005*round(actual/.005)
                ok=.044<size<.096 and abs(actual-size)<.0019
                if abs(size-self.w)>.001:
                    ok=ok and landing is not None and abs(size-self.w)<.0051
                    if ok:
                        ok=safe([u[-1],*u[::-1],*landing,landing[-1]],
                                [v]+[size]*8+[self.w+.025])
                if not ok:
                    self.failed.append(self.p)
                    for back in [*u[::-1],rest]:yield from self.go(back,v)
                    return False
                self.w=size
        return True

    def deliver(self,plan):
        if not (yield from self.lift(plan,'take')):return
        u,v,g,b=plan;self.beta=b;w=self.w
        self.phase='inspect';yield from self.go(INSPECT,0,True)
        views=yield from self.fresh(hold=0)
        eye=in_hand(views,fk(self.o['q'])[0][0],g,cap(w,b,g))
        self.phase='seen';yield INSPECT,0
        route=None
        if eye is not None and abs(eye[0]-g[0])<.34*(w/2+.008):
            print('adjust mm',np.round((eye-cap(w,b,g))*1000,1).tolist(),flush=True)
            route=yield from contact(INSPECT,self.cups,self.top,w,eye)
        if route is None:
            print('no route',flush=True)
            self.failed.append(self.p)
            for q in u:yield from self.go(q,0,True)
            for q in [*u[::-1],rest]:yield from self.go(q,v)
            return
        self.cup,bridge,path=route
        self.phase='around'
        for q in bridge:yield from self.go(q,0,True)
        for i,q in enumerate(path):
            if i==0 and bridge and abs(q[5]-bridge[-1][5])>1.1:
                yield from self.go((q+bridge[-1])*.5,0,True)
            self.phase=f'dock{i}'
            yield from self.go(q,0 if i<6 else w+.025,i<6)
            if i==1 and self.side is not None:
                views=yield from self.fresh(hold=0)
                now=in_hand(views,fk(self.o['q'])[0][0],g,eye)
                if now is not None:
                    print('drift mm',np.round(1000*(now-eye),1).tolist(),flush=True)
                    yield q,0
                    correct(path,eye-now,w,bridge[-1])
        self.phase='home'
        for q in bridge[::-1]:yield from self.go(q,w+.025)
        if not bridge:yield from self.go(rest,w+.025)
        far=self.side is not None
        ok=yield from self.verify(self.cup-(w/2+.008)*Z,w/2,'check',far)
        self.cups=[(p,s) for p,s in self.cups if np.linalg.norm(p-self.cup)>.04]
        if not ok and all(np.linalg.norm(p-self.cup)>.04 for p in self.missed):
            # A cup may have flipped over or a ball may be occluded. Do
            # not send the next ball to the old coordinates blindly.
            self.missed.append(self.cup)
            if max(self.scores)<.18:
                views=yield from self.fresh(.25)
                for p,s in sockets(views,self.top,far):
                    if np.linalg.norm(p-self.cup)<.006:self.cups.append((p,-2.))

        if far:yield from self.go(rest,.075)

    def verify(self,p,r,phase,far=False):
        scores=[]
        for delay in [.14,.45]:
            views=yield from self.fresh(delay)
            scores.append(occupied(self.side if far else self.empty,views,p,r))
        self.phase=phase;yield EAST if far else rest,.075
        self.scores=scores
        held=min(scores)>.31
        print(phase,'stayed' if held else 'uncertain',np.round(scores,2).tolist(),flush=True)
        return held

    def play(self):
        self.phase='observe';views=yield from self.fresh()
        self.w=.03
        self.empty=views;self.top=crown(views)
        if self.top is None:return
        self.cups=sockets(views,self.top)
        yield self.o['q'],.064
        pose=find_star(views)
        if pose is None:return
        p,a=pose
        yield self.o['q'],.064
        path=star_plan(self.o['q'],p,a,self.top)
        if path is None:return
        for i,(q,w) in enumerate(path):
            self.phase=f'star{i}'
            yield from self.go(q,0 if w<.04 else w,4<=i<13)
            if 3<=i<13 and abs(self.o['gripper_width']-.03)>.006:raise Stop
        self.phase='home';yield from self.go(rest,.067)
        if not (yield from self.verify(self.top+.108*Z,.052,'starcheck')):return
        # Observe occluded sites from the transit pose before using them.
        self.side=None
        for _ in range(13):
            if self.o['time']>370:return
            if not self.cups:
                if self.side is not None or blocked(rest,.075,EAST,.075):return
                self.phase='home';yield from self.go(EAST,.075)
                self.side=yield from self.fresh()
                self.cups=sockets(self.empty+self.side[:2],self.top,True)
                yield from self.go(rest,.075)
                if not self.cups:return
            tracks=yield from self.scan()
            plan=yield from self.select(tracks)
            if plan is False:return
            if plan:yield from self.deliver(plan)


policy=Player()
