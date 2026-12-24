"""Run the actual per-scan filters without the planner against fixed recordings from Isaac."""
from collections import Counter
from scipy.optimize import linear_sum_assignment
from vis import *
from light import lights
from agent import Builder, seated
import standing_view


def scans(mode):
    n = Counter()
    du = []
    for i in range(16):
        cams, lab = load(i)
        parts = Builder(None).scan(lights(cams, mode))
        n['total'] += len(lab)
        n['estimates'] += len(parts)
        n['upright'] += sum(r[2,2] > .999 for f,c,r in lab)
        n['called_up'] += sum(p.up for p in parts)
        if not parts: continue
        d = np.array([[np.linalg.norm(p.xy-c[:2]) for p in parts] for f,c,r in lab])
        for a,b in zip(*linear_sum_assignment(d.clip(max=30))):
            if d[a,b] >= 30: continue
            f,c,r = lab[a]
            p = parts[b]
            n['match30'] += 1
            if f != p.f: continue
            n['form30'] += 1
            e = np.arccos(np.clip(p.r[:,2] @ r[:,2],-1,1))/DEG
            if d[a,b] < 4 and e < 20: n['pose4'] += 1
            if p.up and r[2,2] > .999: du.append(d[a,b])
            if e > 90: n['reversed'] += 1
    print(mode, dict(n),len(du),'correctly upright; p50,p90,max mm', np.round(np.percentile(du,[50,90,100]),3) if du else '-')


def seats(mode):
    n = Counter()
    for i in range(12):
        cams, lab = standing_view.load(i)
        lights(cams, mode)
        for j in (2,5,8,10,12):
            f,c,r = lab[j]
            t = np.r_[lab[j-1][1][:2],HEIGHT[f]+(44 if f == 'scarf' else 86)]
            y = np.linalg.norm(c-t) < 1.6 and r[2,2] > .99
            # Test the displacement estimator in isolation: nominal centre and yaw, no tilt.
            q = check(cams,f,t,rz(np.arctan2(r[1,0],r[0,0])))
            hit = bool(seated(q))
            n['TP' if y and hit else 'FN' if y else 'FP' if hit else 'TN'] += 1
            if y != hit: print('seat',mode,i,j,f,'expected',bool(y),'estimate',q)
    print(mode,'seats',dict(n))

if __name__ == '__main__':
    for mode in ('normal','dim','warm','soft'):
        seats(mode)
        scans(mode)
