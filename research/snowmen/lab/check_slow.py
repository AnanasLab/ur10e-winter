"""Numerically replay path validation for the stricter documented limits. No backend or device."""
import os,sys,pathlib,time
S=pathlib.Path(os.environ['S']); sys.path.insert(0,str(S/os.environ.get('PR','work')))
import arm,plan,agent,vision
from vis import load
from sorbonne_control.control import Controller, Guard, target, DT
from sorbonne_control.environment import plan as cubic
from collections import Counter
import numpy as np
class Check:
    def __init__(self):
        self.g=Guard(tcp_limit=.08,stand_margin=.005,self_margin=.007)
        self.c=Controller(guard=self.g,reaction_s=.04)
        self.rates=[]
    def path(self,pts,w,dt):
        self.c.reset(target(pts[0],.001*w))
        steps=cubic(self.c,[(t,p,0.) for t,p in zip(dt,pts[1:])],hold_jaw=True)
        u=np.array(steps)[:,:6]
        v=np.max(abs(u));a=np.max(abs(np.diff(u,axis=0,prepend=np.zeros((1,6)))))/DT
        if v>.18 or a>2+1e-8:raise ValueError('Outside stand dynamics')
        path=pts[0]+np.cumsum(u,axis=0)*DT
        peak=max(np.linalg.norm((arm.fk(b)[1][:,:3]@d[:,:,None])[:,:,0],axis=1).max() for b,d in zip(np.array_split(path,len(path)//256+1),np.array_split(u,len(path)//256+1)))
        self.rates.append((v,a,peak))
    def cycle(self,m,strict,estimate):
        q=m.q;w=m.w; total=0;ws=[w+19,w,w+19];r='OK'
        for (i,j),gap in zip([(0,4),(3,9),(8,12)],ws):
            pts=q[i:j]
            if strict and estimate:
                dq=np.diff(pts,axis=0);d=abs(dq).max(1);J=arm.fk((pts[:-1,None]+dq[:,None]*np.linspace(0,1,7)[None,:,None]).reshape(-1,6))[1][:,:3].reshape(-1,7,3,6)
                dist=np.linalg.norm((J@dq[:,None,:,None])[...,0],axis=2).max(1)
                dt=np.cumsum(np.ceil(np.maximum.reduce([8.75*d,np.sqrt(3.4*d),20.1*dist,np.full(len(d),.16)])/DT))*DT
            elif strict:dt=arm.times(pts,True)
            else:dt=arm.times(pts)
            total+=dt[-1]
            if r=='OK':
                try:self.path(pts,gap,dt)
                except ValueError as ex:r=str(ex)
        return round(float(total),3),r

def scans():
    for i in [*range(16),'b/11/1','b/11/2','b/11/3','b/14/1','b/14/2','b/14/3','d/25/0','d/27/0','d/28/0']:
        cams,_=load(i); b=agent.Builder(None); b.planner=plan.Planner(True); ps=b.scan(cams);dec=b.choose(ps)
        if not dec:print('no plan',i);continue
        yield i,dec[0]

if __name__=='__main__':
    c=Check();times=[];cnt=Counter();r=[]
    for i,m in scans():
        fast,res=c.cycle(m,False,False);slow,reason=c.cycle(m,True,'estimate' in sys.argv);cnt[reason]+=1
        times.append([fast,slow]);print('case',i,m.p.f,round(m.p.theta,1), fast,res,' | ',slow,reason)
    print('median times',np.median(times,axis=0),'max times',np.max(times,axis=0),cnt)
    if c.rates:print('max accepted',np.max(c.rates,axis=0))
