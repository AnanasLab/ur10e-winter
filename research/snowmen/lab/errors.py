"""Join logged moves to independently recorded validation labels. Not in participant ZIP."""
from vis import *
import re,sys

def entries(tag):
 lines=open(S+'/runs/'+tag+'.log').read().splitlines();i=0
 for j,line in enumerate(lines):
    if line.startswith('SCENE'):i=int(line.split()[1]);d=Path(S)/'runs'/tag/str(i);t=-1
    if line.startswith('scan '):
        n=-1
        for k in range(j-1,-1,-1):
            if lines[k].startswith('SCENE'):break
            if lines[k].startswith('debug ') and 'reject' not in lines[k] and (k==0 or not lines[k-1].startswith('grasp')):n+=1
        # infer which saved image by matching the scan and prior board poses
        clock=float(line.split()[1]); t+=1
        dbg=next((x for x in lines[j-1::-1] if x.startswith('debug ') and '|' in x),'')
        ref=np.array([list(map(float,x.split()[1].split(':')[0].split(','))) for x in re.sub('^debug +[.0-9]+ +[.0-9]+ ','',dbg).split(' | ') if x])
    if not line.startswith('move '):continue
    f,c,theta,angle,err,margin,n,goal,a,w,cost=re.search(r'move (\w+)\(\[([^]]+)\] θ(\d+) φ(-?\d+) err([.0-9]+) \+([.0-9]+) n(\d+)\) -> \[([^]]+)\] θ(\d+) w([.0-9]+) c([.0-9]+)',line).groups()
    c=np.fromstring(c,sep=' ');goal=np.fromstring(goal,sep=' ');theta=int(theta);a=int(a);angle=int(angle)
    files=sorted(d.glob('*/label.npz'),key=lambda p:int(p.parent.name));best=np.inf
    for u in range(t,len(files)):
        l=np.load(files[u]);x=l['p'][:,:3,3]*1000
        dist=np.linalg.norm(x-ref)
        if dist<best:best=dist;t=u
        if dist<.2:break
    if best>2:continue
    l=np.load(files[t]);x=l['p'];r=x[:,:3,:3];center=x[:,:3,3]*1000+r[:,:,2]*np.array([HEIGHT[z] for z in l['forms']])[:,None];idx=np.argmin(np.linalg.norm(center-c,axis=1));form=str(l['forms'][idx]);r=r[idx]
    act=np.arccos(r[2,2].clip(-1,1))/DEG;rot=np.arctan2(r[1,0],r[0,0])/DEG if theta==0 else np.arctan2(r[1,2],r[0,2])/DEG
    delta=np.linalg.norm(center[idx,:2]-c[:2]);az=(rot-angle+180)%360-180
    cmd=[];post='';gap=None;dt=0
    for row in lines[j+1:]:
        if row.startswith('debug '):dt=float(row.split()[1])-clock
        if row.startswith('grasp '):gap=float(row.split()[1])-float(row.split()[2])
        if row.startswith(('move ','scan ','RESULT ')):break
        if row.startswith(('stage ','no grip','not seated','rejected','seat ','stop ')):cmd.append(row)
    if not cmd:continue
    ok=('θ0 ' in cmd[0] if cmd[0].startswith('stage ') else cmd[0].startswith('seat ') and len(cmd)==2)
    if cmd[-1].startswith('not seated'):ok=False
    m=f'{tag}/{i}/{t}'
    yield dict(src=m,f=f,th=theta,a=a,x=c[0],y=c[1],ins=goal[2]>60,goal=goal[:2],err=float(err),margin=float(margin),n=int(n),true=form,act=act,az=az,angle=angle,d=delta,w=float(w),gap=gap,ok=ok,cmd=cmd,dt=dt,r=r)

if __name__=='__main__':
 for tag in sys.argv[1:]:
    for v in entries(tag):
        print('{src:8} {f:9} {th:3}→{a:2}  {n}v  e{err:.1f} +{margin:.2f} xy{d:5.1f}  θ{act:4.0f} Δφ{az:5.1f} w{w:4.1f}'.format(**v),f"{v['gap']:5.1f}" if v['gap'] else ' '*5, '%5.1fs'%v['dt'],v['true'] if v['true']!=v['f'] else ('insert' if v['ins'] else 'turn'),'OK' if v['ok'] else v['cmd'][-1][:60])
