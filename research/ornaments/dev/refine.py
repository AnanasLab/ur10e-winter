import spheres as mod
from measure import *
import sys

def alt(evs,p,fast=False):
 scores=[]
 for c,off,im,_ in evs:
  uv=contour(c,p,p[:,2],T[::2 if fast else 1])-off
  offcenter = uv - (c.project(p)-off)[:,None]
  step=offcenter/np.maximum(np.linalg.norm(offcenter,axis=2,keepdims=True),1)
  peak=lookup(im,uv);outside=lookup(im,uv+3.1*step)
  rim=np.clip((peak-.12)*9,0,1)*np.clip((.19-outside)*9,0,1)
  scores.append(((1-weight)*(peak-.68*outside)+weight*rim*.31).mean(1))
 return np.array(scores).T

if __name__=='__main__':
 import measure
 for weight in (.65,.95,.40):
  print('weight',weight)
  mod.score=alt
  measure.assess()
