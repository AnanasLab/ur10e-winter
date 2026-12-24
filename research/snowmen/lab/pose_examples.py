"""Visualise the frozen participant's predictions on RGB. Labels are added for the report only."""
from vis import *
from agent import Builder
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
import csv

def sample(i):
    views, truth = load(i)
    builder=Builder(None)
    try:
        parts = builder.scan(views)
    finally:builder.planner.guard.close()
    D=np.array([[np.linalg.norm(p.xy-c[:2]) for p in parts] for _,c,r in truth]);match=dict(zip(*linear_sum_assignment(D.clip(max=30))))
    for k,(f,c,r) in enumerate(truth):
        if k not in match or D[k,match[k]]>=30:continue
        p=parts[match[k]];d=D[k,match[k]]; a=np.degrees(np.arccos(np.clip(p.r[:,2]@r[:,2],-1,1)))
        yield k, (f,c,r),p,d,a,views

if __name__=='__main__':
 for i in [0,1,2,6,10]:
    for k,(f,c,r),p,d,a,vs in sample(i):
        if i not in (0,1) and a<45:continue
        print('%s/%s %s %.1f°->%s %.1f° %.1fmm %.1f°'%(i,k,f,np.degrees(np.arccos(r[2,2].clip(-1,1))),p.f,p.theta,d,a),'|',' '.join('%s:%dp%s'%(v.key[:2],np.linalg.norm(v.uv(c+34*r[:,2])-v.uv(c)),tuple(map(int,v.uv(c)))) for v in vs))
