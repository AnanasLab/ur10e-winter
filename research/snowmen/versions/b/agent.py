"""Snowmen. Only SDK observations and the supplied public robot model are used."""
import numpy as np
from arm import Q0,times,poses
from plan import Planner,HEIGHT,KEYS
from vision import views,find,fit,check

class Stop(Exception):pass

class Robot:
    def __init__(self,env):self.env=env;self.o=env.observe()
    async def fresh(self,delay=.06):
        t=self.o['time']+delay
        while True:
            self.o=o=await self.env.next_observation(self.o['tick'])
            if o['time']>t+2.:raise Stop('camera timeout')
            if len(o['frames'])==4 and min(v['capture'] for v in o['frames'].values())>=t and np.max(abs(o['dq']))<.005:
                return views(o)

    async def jaw(self,width):
        result=await self.env.gripper.target(width*.001)
        self.o=self.env.observe()
        if result['status']!='succeeded':raise Stop(result)
        return self.o['gripper_width']*1000

    async def arm(self,q):
        pts=np.vstack([self.o['q'],q]);dt=times(pts)
        for slow in (1,1.3):
            result=await self.env.follow_trajectory(dt*slow,q,expected_start=pts[0])
            self.o=self.env.observe()
            if result['status']=='succeeded' and np.max(abs(self.o['q']-q[-1]))<.003:return True
            if result['status']!='rejected':raise Stop(result)
            if not any(w in result['reason'] for w in ['Speed','Stop at']):break
        print('rejected',result);return False

    async def execute(self,m):
        q=m.q;w=m.w;opened=w+19
        if abs(await self.jaw(opened)-opened)>2:raise Stop('jaw not open')
        if not await self.arm(q[1:4]):return False
        gap=await self.jaw(w-6.5)
        print('grasp',round(gap,2),round(w,2))
        held=w-5.9<gap<w+6
        if held:held=await self.arm(q[4:9])
        await self.jaw(opened)
        if not await self.arm(q[9:] if held else q[2::-1]):raise Stop('retreat')
        return held

class Builder:
    def __init__(self,robot):
        self.robot=robot;self.plan=Planner().plan;self.towers=[];self.failed=[]
        self.base=self.body=None;self.confirmed=[];self.moves=0

    def attempts(self,p):return sum(f==p.f and np.linalg.norm(x-p.xy)<35 for f,x in self.failed)

    def choose(self,parts):
        def rank(p):
            return (6*self.attempts(p)+p.err+abs(p.c[0])/500+max(0,abs(p.c[1])-148)/60+
                    (0 if p.up else 8+max(0,p.theta-90)*.07-min(.45,p.margin)))
        ordered=sorted([p for p in parts if self.attempts(p)<2],key=rank)
        bases=[self.base] if self.base else [p for p in ordered if p.f=='base' and p.up]
        want=KEYS[2:] if self.body else ['scarf']
        targets=[p for p in ordered if p.f in want]
        if not targets or (not self.body and not any(p.f in KEYS[2:] for p in ordered)):return
        carry=self.towers+([self.base.xy] if self.base else [])
        if bases:
            for b in bases:
                for p in targets:
                    if not p.up:continue
                    m=self.plan(p,parts,self.towers,b)
                    if m:return m,b
            for p in targets:
                if p.up:continue
                m=self.plan(p,parts,carry)
                if m:return m,None
        pool=targets if bases else [p for p in ordered if p.f=="base"]
        if not bases:
            for p in pool:
                m=self.plan(p,parts,carry)
                if m:return m,None
        # When a direct approach is blocked, change the grasp at a staging site.
        for p in pool:
            if p.up and abs(p.c[0])<400 and abs(p.c[1])<155:continue
            m=self.plan(p,parts,carry,relocate=True)
            if m:return m,None
        if not self.base:
            for b in bases:
                if abs(b.c[0])>400 or abs(b.c[1])>145:
                    m=self.plan(b,parts,carry)
                    if m:return m,None

    async def build(self):
        bot=self.robot
        cams=await bot.fresh(1.6)
        while bot.o['time']<394 and self.moves<8:
            blocked=self.towers+([self.base.xy] if self.base else [])
            parts=[]
            for c in find(cams):
                if any(np.linalg.norm(c[:2]-a)<70 for a in blocked):continue
                p=fit(cams,np.r_[c[:2],26.])
                if p and p.n>=2 and p.err<2.6 and np.linalg.norm(p.xy-c[:2])<34:parts.append(p)
            print('scan',round(bot.o['time'],2),len(self.towers),parts)
            decision=self.choose(parts)
            if not decision:break
            m,b=decision;print('move',m)
            self.moves+=1
            if not await bot.execute(m):
                self.failed.append((m.p.f,m.p.xy));print('no grip')
                cams=await bot.fresh();continue
            cams=await bot.fresh()
            if m.insert:
                pred=np.r_[b.xy,HEIGHT[m.p.f]+(44 if m.p.f=='scarf' else 86)]
                checks=[]
                for i in range(2):
                    if i:cams=await bot.fresh(.22)
                    d=check(cams,m.p.f,pred,m.r);print('seat',d)
                    if d and np.linalg.norm(d[0])<4.2 and d[1]>.58:checks.append(d[0])
                if len(checks)==2 and np.linalg.norm(checks[1]-checks[0])<2.8:
                    self.moves=0
                    if m.p.f=='scarf':self.base=b;self.body=(m.p.f,pred,m.r)
                    else:
                        self.confirmed.append((m.p.f,pred,m.r))
                        self.towers.append(b.xy);self.base=self.body=None
                        print('confirmed',len(self.towers))
                else:
                    print('not seated');self.failed.append((m.p.f,m.p.xy))
                    if self.body:
                        d=check(cams,*self.body)
                        if not d or np.linalg.norm(d[0])>4.5 or d[1]<.5:
                            self.towers.append(b.xy);self.base=self.body=None
            else:
                p=fit(cams,np.r_[m.goal[:2],HEIGHT[m.p.f]],[m.p.f])
                print('stage',p)
                if not p or not p.up or np.linalg.norm(p.xy-m.goal[:2])>30:self.failed.append((m.p.f,m.p.xy))

        if self.confirmed:
            cams=await bot.fresh(.5)
            print("final",[check(cams,*t) for t in self.confirmed])

async def run(env):
    try:await Builder(Robot(env)).build()
    except Stop as ex:print('stop',ex)
