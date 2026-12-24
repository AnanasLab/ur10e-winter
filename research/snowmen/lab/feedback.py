"""Fault injection on a frozen Isaac observation through the isolated async worker.
No simulation or live hardware. Never send proposed targets to a controller.
"""
import os,hashlib,tempfile
from pathlib import Path
import cv2 as cv
import numpy as np
from sorbonne.model import Q0,table_pose
from service.projects import validate
from service.worker import Project
cv.setNumThreads(1)
S=Path(os.environ['S'])
class Recorder:
    def __init__(self, names, name):
        self.names=names; self.name=name
        self.t=0.; self.ids={}; self.last=None; self.width=.08;self.q=Q0.copy(); self.log=[]
        scene=S/'runs/d/25/0'; self.o=np.load(scene/'obs.npz')
        self.images={k:cv.imread(str(scene/(k+'.png')))[:,:,::-1].copy() for k in names}
    def observation(self):
        t=self.t
        # A stale image is perceptually identical. Only its exposure changes.
        delay=[.09,.15,.25,.32]
        if self.name=='frozen':delay[-1]=t
        if self.name=='stale_after':delay[-1]=t if self.log else .32
        frames={k:dict(capture=t-d,K=self.o['K'+k],T_base_camera=table_pose()@self.o[k]) for k,d in zip(self.names,delay)}
        dq=np.zeros(6);dq[0]=.012 if self.name=='moving' and t<2.8 else 0.
        self.ts=min(f['capture'] for f in frames.values())
        return dict(time=t,tick=round(t/.008),q=self.q,dq=dq,gripper_width=self.width,
                    q_image=Q0,image_age=.09,image=0,images=self.images,frames=frames)
    def call(self,op,**kw):
        if op=='observe':
            if 'after' in kw:self.t+=.40
            return self.observation()
        if op=='status':return self.ids[kw['id']]
        assert op=='send' and len(self.log)<8
        assert self.ts>=1.6-1e-8 or self.log
        assert 'replace' not in kw or kw['replace'] is None
        if self.name=='moving':assert self.t>=2.8
        stat='succeeded';reason=''; channel=kw['channel']
        tag=channel
        if channel=='gripper':
            self.width=kw['width'];tag='open' if self.width>.07 else 'close'
            if self.name=='jaw_missing':self.width=None
            if self.name=='jaw_blocked':self.width=.012
            if tag=='close' and self.name!='empty':self.width+=.005
        else:
            tag='arm'+str(len(kw['q']))
            assert np.max(abs(self.q-np.asarray(kw['expected_start'])))<.00001
            if self.name in ('reject','dynamics') and len(self.log)==1:
                self.at=np.array(kw['t']); stat='rejected'; reason='Speed or acceleration at tick 30' if self.name=='reject' else 'Outside stand dynamics'
            elif self.name=='cancel':stat='canceled'
            else:
                if self.name in ('reject','dynamics'):
                    assert self.ts > self.log[1][-1]
                    assert kw['t'][-1]>2*self.at[-1]
                    dq=np.diff(np.vstack([self.q,kw['q']]),axis=0);dt=np.diff([0,*kw['t']])
                    rate=np.max(1.5*abs(dq)/dt[:,None]);accel=np.max(6*abs(dq)/dt[:,None]**2)
                    print('retry', self.name, 'T',self.at[-1],kw['t'][-1],'rad/s, rad/s²',round(rate,4),round(accel,4))
                    assert rate<=.18 and accel<=2
                if self.name=='reject_loaded' and len(self.log)==3:
                    stat='rejected'; reason='No clearance'
                if stat=='succeeded':self.q=np.array(kw['q'][-1]);self.t+=kw['t'][-1]
                if self.name=='q_mismatch':self.q[0]+=.01
        self.log.append((tag,stat,round(self.t,3)))
        self.ids[kw['id']]=dict(status=stat,reason=reason)
        if (self.name in ['moving','delay','reject','dynamics'] and stat=='succeeded' and channel=='arm') or (self.name in ['empty','reject_loaded'] and len(self.log)==(5 if self.name=='empty' else 6)):
            self.t=396. # end of offline observation; stale_after exercises camera timeout instead
        return True

source=(S/'Snowmen.zip').read_bytes();print('SHA256',hashlib.sha256(source).hexdigest())
# A partially exercised transaction is stopped at the recording boundary by canceled status.
with tempfile.TemporaryDirectory(dir=S) as d:
    root=Path(d)/'project'; meta=validate(source,root)
    for name,want in [('frozen',[]),('jaw_missing',['open']),('jaw_blocked',['open']),('q_mismatch',['open','arm3']),('cancel',['open','arm3']),('stale_after',['open','arm3','close','arm5','open','arm3']),('empty',['open','arm3','close','open','arm3']),('reject',['open','arm3','open','arm3']),('dynamics',['open','arm3','open','arm3']),('reject_loaded',['open','arm3','close','arm5','open','arm3']),('moving',['open','arm3']),('delay',['open','arm3'])]:
        r=Recorder(meta['cameras'],name)
        fn=r.call
        def dispatch(op,**kw):
            result=fn(op,**kw)
            if op=='send' and name in ('delay','reject','dynamics','moving') and len(r.log)==len(want):
                r.ids[kw['id']].update(status='canceled',reason='end of recording')
            return result
        r.call=dispatch
        with Project(root) as proc:proc.interact(r)
        print(name,r.log,'end',round(r.t,2)); assert [x[0] for x in r.log]==want
        if name in ('empty','reject_loaded'):assert np.max(abs(r.q-Q0))<1e-7
        if name=='frozen':assert r.t>=3.6
        if name=='stale_after':assert r.t-r.log[-1][2]>=2.
print('PASS: 12 isolated feedback sequences; no commands executed')
