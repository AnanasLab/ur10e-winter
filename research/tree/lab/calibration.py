"""Sensitivity of the frozen vision code to extrinsic misregistration on Isaac RGB.
No command API, no new scene. A fixed per-camera offset applies to an entire
trial (both wrist views). Across layouts its direction changes reproducibly.
"""
from pathlib import Path
import hashlib, json, zipfile
import numpy as np
import cv2 as cv
from scipy.optimize import linear_sum_assignment
from data import T,load,scan
from vision import look,treetop


def unit(rng):
    n=rng.normal(size=3)
    return n/np.linalg.norm(n)


def bias(frames,offset,mm,deg):
    result=frames.copy()
    for key,(direction,axis) in offset.items():
        x=frames[key]['T_base_camera'].copy()
        x[:3,3] += direction*(mm*.001)
        x[:3,:3]=x[:3,:3] @ cv.Rodrigues(axis*np.deg2rad(deg))[0]
        result[key]=dict(frames[key],T_base_camera=x)
    return result


def measure(levels):
    with zipfile.ZipFile(T/'FirLane.zip') as archive:
        assert archive.read('vision.py')==(T/'proj/vision.py').read_bytes()
    all_rows=[]
    for idx,seed in enumerate(list(range(40,56))+list(range(100,136))):
        rng=np.random.default_rng(8155+seed)
        offset={name:(unit(rng),unit(rng)) for name in ('wrist','left','right')}
        o,ref=load(seed,('left','right'))
        obs={z:scan(seed,z,o) for z in (-1,1)}
        for mm,deg in levels:
            views={s:dict(x,frames=bias(x['frames'],offset,mm,deg)) for s,x in obs.items()}
            tip=treetop(views[-1]);est=[]
            if tip is not None:
                est=[g[0] for s,x in views.items() for g in look(x,tip,s)]
            # Score afterwards. No evaluator coordinate substitutes a missing detection.
            real=np.array([p[:2,3] for _,_,p in ref]);found=np.array(est).reshape(-1,2)
            cost=1000*np.linalg.norm(real[:-1,None]-found,axis=-1)
            i,j=linear_sum_assignment(np.minimum(35.,cost));errors=cost[i,j]
            matches=errors<30
            if tip is not None:
                centre_error=1000*np.linalg.norm(tip-real[-1]);delta=(found[j]-tip)-(real[i]-real[-1]);rel=1000*np.linalg.norm(delta,axis=1)
            else:centre_error=None;rel=np.array([])
            all_rows.append(dict(seed=seed,translation_mm=mm,angle_deg=deg,centre_mm=centre_error,within20=int((errors<20).sum()),
                          extra=int(len(est)-matches.sum()),relative_errors_mm=rel[matches].tolist()))
        if idx%10==0:print('Reviewed',idx+1,'of 52 Isaac starts',flush=True)
    summary=[]
    for mm,deg in levels:
        data=[r for r in all_rows if (r['translation_mm'],r['angle_deg'])==(mm,deg)]
        tip=[r['centre_mm'] for r in data if r['centre_mm'] is not None]
        rel=[e for r in data for e in r['relative_errors_mm']]
        level=dict(translation_mm=mm,angle_deg=deg,usable_tips=len(tip),layouts=len(data),
            tip_p50_p95_mm=np.percentile(tip,[50,95]).round(2).tolist(),detected_under20=sum(r['within20']for r in data),
            extra=sum(r['extra']for r in data),relative_p50_p95_mm=np.percentile(rel,[50,95]).round(2).tolist(),pairs=len(rel))
        summary.append(level);print(level,flush=True)
    output=dict(sha256=hashlib.sha256((T/'FirLane.zip').read_bytes()).hexdigest(),summary=summary,raw=all_rows)
    (T/'evidence/calibration.json').write_text(json.dumps(output,indent=2)+'\n')

if __name__=='__main__':measure([(0,0),(2,.15),(5,.35),(10,.7)])
