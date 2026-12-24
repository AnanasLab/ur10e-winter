"""Bench for the extra turn/release and insertion options: test measured final poses in Isaac."""
import sys,os,time
from pathlib import Path
S=Path(os.environ['S']); sys.path.insert(0,str(S/'work'))
import arm,plan,vision,agent
from vis import load
from bench import Lab,Env,make,np,R,prop,size

def play(l,m):
    q=m.q; w=m.w
    def traj(i,j):l.send('arm',q=q[i:j],t=arm.times(q[i-1:j]))
    l.jaw(w+19);traj(1,4);l.jaw(plan.closed(m.p,w));gap=l.e.observe()['gripper_width']*1000;traj(4,9);l.jaw(w+19);traj(9,12);l.pause(2.)
    return gap

def turn(l):
    for key in ['d/25/18','d/25/19','d/25/20']:
        cams,lab=load(key); towers=[np.array(a) for a in [[144.3,179.1],[-144.1,-11.2]]]
        b=agent.Builder(None);b.towers=towers;ps=b.scan(cams);p=next(x for x in ps if x.f=='base');m=b.plan(p,ps,towers)
        print('turn',key,m);specs=[];protected=[]
        for i,(f,c,r) in enumerate(lab):
            a=c-vision.HEIGHT[f]*r[:,2];name=('base','body','head')[i%3]+str(i//3)
            z=size[f];specs.append(prop(name,f,a*.001,np.array(z[:3])*.001,z[3]*.001,R.from_matrix(r)))
            if min(np.linalg.norm(a[:2]-xy) for xy in towers)<5:protected.append(i)
            if np.linalg.norm(c[:2]-p.xy)<8:idx=i
        if m is None:continue
        l.start(specs);l.pause(.36)
        initial=[l.get(i)[0] for i in protected];gap=play(l,m)
        shifts=[np.linalg.norm(l.get(i)[0]-a) for i,a in zip(protected,initial)]
        print('end',key,'gap',round(gap,2),'angle',round(np.arccos(l.get(idx)[1][2,2].clip(-1,1))/arm.DEG,2),'protected',len(protected),'shifts mm',np.round(shifts,2),'max tilt',round(max(np.arccos(np.clip(l.get(i)[1][2,2],-1,1))/arm.DEG for i in protected),2))

def insertion(l):
    d,e=[list(map(str.split,(S/'runs'/('insert_'+a+'.log')).read_text().splitlines())) for a in 'de']
    for a,b in zip(d,e):
        if len(a)==len(b) or len(b)!=11:continue
        i,f,x,y,u,v,yaw= b[:7];x,y,u,v,yaw=map(float,(x,y,u,v,yaw));goal=44 if f=='scarf' else 86
        items=[make('base',u,v)];
        if f!='scarf':items.append(make('scarf',u,v,44.1))
        items.append(make(f,x,y,phi=yaw));l.start(items);l.pause(.35)
        base=vision.Part('base',np.array([u,v,24.]),np.eye(3),0,1,4)
        p=vision.Part(f,np.array([x,y,vision.HEIGHT[f]]),arm.rz(yaw*arm.DEG),0,1,4)
        mv=plan.Planner().plan(p,[p,base],[],base)
        if not mv:print('SKIP',i);continue
        try:
            gap=play(l,mv);c,r=l.get(-1);err=c-[u,v,goal];upright=r[2,2]>.99;passed=np.linalg.norm(err)<2 and upright
            print('insert',i,f,'OK' if passed else 'FAIL',round(gap,2),err.round(2),np.round((mv.r.T@r)[:,2],3))
        except Exception as ex:print('fail',i,str(ex)[:110])

with Env(engine='isaac',quality='off') as e:
    lab=Lab(e);turn(lab);insertion(lab)
