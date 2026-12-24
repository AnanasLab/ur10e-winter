"""Evaluation on saved Isaac exposures. Not distributed with the project."""
import sys, os
if os.getenv('TEST_CODE'):
    sys.path.insert(0, os.environ['TEST_CODE'])
from photo import check
from data import read, Path, np
from agent import Player
from planner import star_plan
from vision import find_star, crown, cameras, Z
from magnets import in_hand, sockets
from motion import offset
from hang import cap
from time import perf_counter


def poses():
    times=[]
    for i in range(17,29):
        obs = read(i)[0]
        v = cameras(obs)
        top = crown(v)
        p, a = find_star(v)
        t=perf_counter()
        gen = star_plan(obs['q'], p, a, top, sockets(v, top))
        while True:
            try:
                next(gen)
            except StopIteration as e:
                plan=e.value
                break
        times.append(round(1e3*(perf_counter()-t),2))
        assert plan is not None, i
        assert len(plan)==15
    print('OK 12 star paths ms', times)


def hands():
    errors=[];unknown=[]
    for file in sorted(Path('data').glob('*-seen.pkl')):
        if file.name.split('-')[0] not in ('fir','berries','cones','sprig','pine'):continue
        o,R,(k,w,b,cup,tcp)=read(file.stem)
        g=offset(w)+Z*.017
        q=cap(w,b,g)
        eye=in_hand(cameras(o),tcp,g,q)
        if eye is None:unknown.append(file.stem);continue
        t=R[k];gt=t[:3,3]+t[:3,2]*(w/2+.00788);d=tcp[:3,:3].T@(gt-tcp[:3,3])
        errors.append([np.linalg.norm(d-q),np.linalg.norm(d-eye)])
    print('hand',len(errors),'err mm median p90 max raw vs calibrated',np.percentile(np.array(errors)*1e3,[50,90,100],0).round(2).tolist(),'not confirmed',unknown)

if __name__=='__main__':
    poses(); hands()
    for gain,gamma in [([1]*3,1),([.76]*3,1),([1.13,1.04,.91],.90),([.86,.97,1.12],1.16)]:check(gain,gamma)
