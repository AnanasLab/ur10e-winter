"""Dry geometry on the recorded Isaac development sample, no hardware or execution."""
from data import read
import numpy as np, motion, hang, planner, vision, magnets
from time import perf_counter
from collections import Counter
from motion import Z,rest,safe,blocked,offset,Guard

def evaluate(gen):
 parts=[]
 while True:
  t=perf_counter()
  try:next(gen)
  except StopIteration as e:
   parts.append(1e3*(perf_counter()-t));return e.value,parts
  parts.append(1e3*(perf_counter()-t))

def sample():
 stars=[];sphere=[]
 for i in range(17,29):
  obs,R,S=read(i);v=vision.cameras(obs);top=vision.crown(v)
  p,a=vision.find_star(v); cups=magnets.sockets(v,top)
  stars.append((i,p,a,top,cups))
  for k,T in R.items():
   if k.startswith('ball'):sphere.append((i,k,T[:3,3].copy()))
 return stars,sphere

def study(stars,sphere,guard):
 motion.check=guard;print('margins',motion.check.stand_margin,motion.check.self_margin)
 arrivals=[];times=[]
 for i,p,a,top,cups in stars:
  path,dt=evaluate(planner.star_plan(rest,p,a,top,cups));times.extend(dt)
  if path:arrivals.append(i)
 print('star plans',len(arrivals),arrivals,'ms p90,max',np.round(np.percentile(times,[90,100]),1))
 clr=Counter()
 for w in [.045,.055,.065,.075,.085,.095]:
  g=hang.centre_offset(w) if hasattr(hang,'centre_offset') else offset(w)+Z*.017;eye=hang.cap(w,73,g);arr=[];times=[];taken=0;setdown=0
  for x in [-.291,-.27,-.252]:
   t=np.array([x,-.012,.596]);su=''
   for idx,p in enumerate(magnets.sites(t)):
    if idx in [3,4,5,6]:continue
    plan,dt=evaluate(hang.contact(hang.INSPECT,[(p,1.2)],t,w,eye));su+=('.' if plan else 'X');times+=dt
    clr['dock']+=int(plan is not None)
   arr.append(su)
  for x in np.linspace(.24,.54,9):
   p=np.array([x,.205,w/2]);take,_=evaluate(hang.grab(rest,p,hang.AZ,.013));take2,_=evaluate(hang.grab(rest,p,hang.AZ,.013,True));taken+=int(bool(take));setdown+=int(bool(take2))
  print('by width',w,'max ms',round(max(times)),*arr,'grasp+place',taken,setdown)
  clr['take']+=taken;clr['place']+=setdown
 for i,k,p in sphere:
  pick,_=evaluate(hang.grab(rest,p,hang.AZ,.013,True));clr['primary']+=int(bool(pick))
  if p[1]>.09:
   direct,_=evaluate(hang.grab(rest,p,hang.AZ,.013,False));clr['direct']+=int(bool(direct))
 print('totals',clr)
 return clr

if __name__=='__main__':
 stars,sphere=sample();study(stars,sphere,motion.check)
 study(stars,sphere,Guard(stand_margin=.005,self_margin=.007))
