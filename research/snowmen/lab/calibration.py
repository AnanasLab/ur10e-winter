"""Sensitivity of actual participant scan() to errors in T_base_camera. No simulator connection.
Labels from separate NPZ files only enter the scoring of the frozen scan result.
"""
from vis import load, Rotation, np, DEG
from agent import Builder
from scipy.optimize import linear_sum_assignment

# One fixed 4-camera miscalibration per trial, with the same directions at both scales.
rng = np.random.default_rng(3497)
axes = rng.normal(size=(4,4,2,3))
axes /= np.linalg.norm(axes,axis=3,keepdims=True)

def evaluate(trial, mag):
    n = total = rev = matches = poses = up = false_up = 0
    xy, pairs = [], []
    for i in range(16):
        cams, lab = load(i)
        for v,(dt,dr) in zip(cams,axes[trial]):
            v.c += mag*dt
            v.r = Rotation.from_rotvec(dr*mag*.1*DEG).as_matrix() @ v.r
        ps = Builder(None).scan(cams)
        n += len(ps); total += len(lab)
        up += sum(r[2,2] > .999 for f,c,r in lab)
        false_up += sum(p.up for p in ps)
        if not ps:continue
        d = np.array([[np.linalg.norm(p.xy-c[:2]) for p in ps] for f,c,r in lab])
        errors=[]
        for row,col in zip(*linear_sum_assignment(d.clip(max=30))):
            f,c,r = lab[row]; p = ps[col]
            if d[row,col] >= 30 or p.f != f: continue
            matches += 1
            ax = np.arccos(np.clip(p.r[:,2] @ r[:,2],-1,1))/DEG
            rev += int(ax>90); poses += int(d[row,col]<4 and ax<20)
            if r[2,2] > .999 and p.up:
                xy.append(d[row,col]);false_up-=1
                errors.append((f,p.xy-c[:2]))
        for a,x in errors:
            if a!='base':continue
            for b,y in errors:
                if b!='base':pairs.append(np.linalg.norm(x-y))
    print('offset_mm',mag,'rot_deg',round(mag*.1,3),'trial',trial,'total',total,'estimates',n,'form',matches,'pose4',poses,'reversed',rev,'up',len(xy),'/',up,'false_up',false_up,'p50 p90 max mm',np.round(np.percentile(xy,[50,90,100]),3),'paired',len(pairs),np.round(np.percentile(pairs,[50,90]),3) if pairs else '---')
    return xy,pairs
for mag in [0,.5,1.,2.]:
    err=[];delta=[]
    for rep in range(4 if mag else 1):
        x,y=evaluate(rep,mag);err+=x;delta+=y
    print('pooled',mag,'n',len(err),'p50 p90 max',np.round(np.percentile(err,[50,90,100]),3),'pairs',len(delta),np.round(np.percentile(delta,[50,90]),3))
