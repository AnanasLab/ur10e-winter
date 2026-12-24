"""Short Isaac regressions: adjacent pickups from observations, then insertions with known vertical poses.
The planner is from work/, not the debug camera helpers. Never run as an agent.
"""
import os,sys,pathlib,asyncio
S=pathlib.Path(os.environ['S']); sys.path.insert(0,str(S/'work'))
import arm,plan,vision,agent
from vis import load
from bench import Lab,Env,make,np,R,prop,size

def play(l,m):
    q=m.q; w=m.w
    def traj(i,j):l.send('arm',q=q[i:j],t=arm.times(q[i-1:j]))
    l.jaw(w+19);traj(1,4);l.jaw(plan.closed(m.p,w));gap=l.e.observe()['gripper_width']*1000
    if not plan.closed(m.p,w)+.6<gap<w+(4 if m.insert else 7):raise ValueError('bad grip '+str(gap))
    traj(4,9);l.jaw(w+19);traj(9,12);l.pause(2.)
    return gap

def pairs(l):
    for key,points,idx,adj in [('repeat/104/6',[[506.8,165.0]],9,2),('c/20/46',[[-64.3,86],[-58.1,-98.6],[188.1,89.5],[359.6,-95.5]],6,1)]:
        cams,lab=load(key)
        b=agent.Builder(None);b.towers=list(np.asarray(points));ps=b.scan(cams);dec=b.choose(ps)
        if not dec:print('no plan',key);continue
        m=dec[0];print('pair',key,m);specs=[];protected=[]
        assert m.p.f=='base' and not m.insert and np.linalg.norm(m.p.xy-lab[idx][1][:2])<5
        for i,(f,c,r) in enumerate(lab):
            a=c-vision.HEIGHT[f]*r[:,2];name=('base','body','head')[i%3]+str(i//3)
            z=size[f];specs.append(prop(name,f,a*.001,np.array(z[:3])*.001,z[3]*.001,R.from_matrix(r)))
            if min(np.linalg.norm(a[:2]-xy) for xy in points)<5:protected.append(i)
        l.start(specs);l.pause(.36)
        initial=[l.get(i)[0] for i in protected];adj0=l.get(adj)[0]
        try:gap=play(l,m)
        except Exception as ex:print('error',key,str(ex)[:180]);continue
        shifts=[np.linalg.norm(l.get(i)[0]-a) for i,a in zip(protected,initial)]
        print('end',key,'gap',round(gap,2),'angle',round(np.arccos(l.get(idx)[1][2,2].clip(-1,1))/arm.DEG,2),'XY error mm',round(np.linalg.norm(l.get(idx)[0][:2]-m.goal[:2]),2),'near shift', round(np.linalg.norm(l.get(adj)[0]-adj0),2),'protected',len(protected),'shifts mm',np.round(shifts,2),'max tilt',round(max(np.arccos(np.clip(l.get(i)[1][2,2],-1,1))/arm.DEG for i in protected),2))
        b.planner.guard.close()

def insertion(l):
    # First 12 valid rows; 3 of each part. Identical upright source and support yaw as in grid2.
    rows=[row for row in map(str.split,(S/'runs/insert_f.log').read_text().splitlines()) if len(row)==11]
    pl=plan.Planner()
    for b in rows[:12]:
        i,f,x,y,u,v,yaw= b[:7];x,y,u,v,yaw=map(float,(x,y,u,v,yaw));goal=44 if f=='scarf' else 86
        items=[make('base',u,v)];
        if f!='scarf':items.append(make('scarf',u,v,44.1))
        items.append(make(f,x,y,phi=yaw));l.start(items);l.pause(.35)
        base=vision.Part('base',np.array([u,v,24.]),np.eye(3),0,1,4)
        p=vision.Part(f,np.array([x,y,vision.HEIGHT[f]]),arm.rz(yaw*arm.DEG),0,1,4)
        mv=pl.plan(p,[p,base],[],base)
        if not mv:print('SKIP',i);continue
        try:
            gap=play(l,mv);c,r=l.get(-1);err=c-[u,v,goal];upright=r[2,2]>.99;passed=np.linalg.norm(err)<2 and upright
            ref=l.get(-2)[1];measure=lambda t:round(abs(np.degrees(np.arctan2(t[0,1],t[1,1]))),2)
            print('insert',i,f,'OK' if passed else 'FAIL',round(gap,2),err.round(2),'direction',measure(mv.r),'actual',measure(ref.T@r))
        except Exception as ex:print('fail',i,str(ex)[:110])
    pl.guard.close()
if __name__=='__main__':
 print('versions',*[m.__file__ for m in (arm,plan,vision,agent)])
 with Env(engine='isaac',quality='off') as e:
    lab=Lab(e);pairs(lab);insertion(lab)
