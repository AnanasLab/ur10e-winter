import sys, os, numpy as np,time
from pathlib import Path
sys.path.insert(0,os.getenv('TEST_CODE','dev/larch'))
from hang import *
from magnets import sites,sockets
from planner import star_plan
from vision import crown,cameras,find_star
from data import read

def evaluate(gen):
 parts=[]
 while True:
  t=time.monotonic()
  try:next(gen)
  except StopIteration as e:
   parts.append(1e3*(time.monotonic()-t));return e.value,parts
  parts.append(1e3*(time.monotonic()-t))

def paths():
 for w in [.045,.055,.065,.075,.085,.095]:
  g=offset(w)+Z*.017;eye=cap(w,73,g);arr=[];times=[]
  for x in [-.291,-.27,-.252]:
   t=np.array([x,-.012,.596]);su=''
   for idx,p in enumerate(sites(t)):
    if idx in [3,4,5,6]:continue
    plan,dt=evaluate(contact(INSPECT,[(p,1.2)],t,w,eye));su+=('.' if plan else 'X');times+=dt
   arr.append(su)
  print('by width',w,'upper ms',round(max(times)),*arr)
 for x,y,w in [(.119,.243,.045),(.10,.23,.05),(.12,.249,.06),(.50,.215,.08),(.557,.21,.095)]:
  g,d=evaluate(grab(rest,np.array([x,y,w/2]),AZ,.014));print('pick',x,y,[int(a) for a in d],g is not None)

def stars():
 for i in range(17,29):
  obs,R,_=read(i);v=cameras(obs);top=crown(v);p,a=find_star(v); cups=sockets(v,top)
  t=time.monotonic();plan=star_plan(obs['q'],p,a,top,cups); assert plan is not None
  print('star',i,len(plan),'ms',round(1000*(time.monotonic()-t)))
if __name__=='__main__':paths();stars()
