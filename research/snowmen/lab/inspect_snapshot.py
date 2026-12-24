"""Offline diagnosis for our own pinned source, no controller and no SDK commands."""
import sys,os,hashlib,time
from pathlib import Path
import cv2 as cv,numpy as np
from service.projects import validate
S=Path(os.environ['S']);src=S/'project'; blob=(S/'Snowmen.zip').read_bytes()
assert hashlib.sha256(blob).hexdigest()=='7c6d817c493db19b61c60ce0892bb5bfd76683ed295f55133801d58493d630b5'
meta=validate(blob)
for name,h in meta['files'].items():assert hashlib.sha256((src/name).read_bytes()).hexdigest()==h
sys.path.insert(0,str(src))
import arm,plan,agent,vision
p=Path(sys.argv[1]);o=np.load(p/'obs.npz',allow_pickle=False);cams=[]
for k in meta['cameras']:
    rgb=cv.imread(str(p/(k+'.png')))[:,:,::-1].copy()
    v=vision.View(k,rgb,dict(K=o['K'+k],T_base_camera=arm.TABLE@o[k]));cams.append(v)
    y,x=np.mgrid[-275:275:3,-655:655:3];sample=v.grid(np.stack((x,y,np.full_like(x,26)),axis=2).astype('f'))
    z=sample[:,:,0]*.63+sample[:,:,1]*.37;z=z[z>25];print(k,'table brightness p50/90/99:',np.percentile(z,[50,90,99]).round(1) if z.size else 'dark')
if 'q' in o:print('home error rad',round(float(np.max(abs(o['q']-arm.Q0))),6))
c,e=vision.find(cams);print('candidates',len(c),'+',len(e));b=agent.Builder(None);parts=b.scan(cams)
print('recognized',len(parts));[print(' ',part) for part in parts]
missing=[name for name,group in [('base',['base']),('body',['scarf']),('head',vision.KEYS[2:])] if not any(a.f in group for a in parts)]
if missing:print('MISSING:',','.join(missing))
for slow in (False,True):
    if slow:b.planner=plan.Planner(True)
    try:
        m=b.choose(parts);print('offline',('strict' if slow else 'original'),':',m[0] if m else 'NO PLAN')
    finally:b.planner.guard.close()
print('READ ONLY: no motion commands')
from registration_check import check_registration
check_registration(cams,parts,p)
