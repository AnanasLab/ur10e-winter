import sys,os,time
sys.path.insert(0,os.environ['S']+'/project')
from arm import *
from sorbonne_control import Env
from sorbonne_control.winter_layout import prop,support_points
from sorbonne_control.winter import Winter
from runtime.motion import Motion
from scipy.spatial.transform import Rotation as R
from sorbonne.model import gap

size={'base':(81,81,54,42),'scarf':(74,74,52,27),'hat':(60,58,58,22),'pompom':(56,56,61,18),'earmuffs':(56,56,43,14)}
center={'base':24,'scarf':25.5,'hat':26,'pompom':26,'earmuffs':20}

def make(f,x,y,z=None,phi=0,tilt=0,roll=0):
    r=rz(phi*DEG)@ry(tilt*DEG)@rz(roll*DEG)
    if z is None:z=.1-1000*(support_points(f)@r[2]).min()
    name= {'base':'base0','scarf':'body0'}.get(f,'head0')
    return prop(name,f,np.array([x,y,z])*.001,np.array(size[f][:3])*.001,size[f][3]*.001,R.from_matrix(r))

class Lab:
    def __init__(self,e):self.e=e;self.t0=time.monotonic()
    def start(self,specs,judge=False):
        self.e.scene.monitor=None
        self.e.reset(specs);self.specs=specs
        self.w=Winter('snowmen',1,count=1);self.w.specs=specs
        if judge:self.w.attach(self.e)
        self.m=Motion(self.e);self.n=0
    def send(self,ch,**kw):
        m=self.m; self.n+=1; cmd=dict(channel=ch,id='A'+str(self.n),**kw);m.submit(cmd)
        for i in range(5000):
            info=m.ids[cmd['id']];s=info['status']
            if s!='running':break
            m.step()
        if s!='succeeded': raise ValueError(f'{s} {info}')
    def jaw(self,width):self.send('gripper',width=float(width)*.001)
    def move(self,pp,rr,speed=1):
        q=np.atleast_2d(self.e.controller.x[:6])
        qs=ik(pp,rr)
        if np.any(~np.isfinite(qs)):raise ValueError('bad ik')
        t=times(np.vstack([q,qs]))/speed
        self.send('arm',q=qs,t=t)
    def get(self,i):
        name=self.specs[i]['name'];p=np.linalg.inv(TABLE)@self.e.scene.truth['objects'][name]['pose']
        return p[:3,3]*1000,p[:3,:3]
    def log(self,tag='',idx=-1):
        p,r=self.get(idx);o=self.e.observe();
        print('%-7s %5.2f %5.1f | '%(tag,o['time'],o['gripper_width']*1000),p.round(2),r[:,2].round(3),R.from_matrix(r).as_euler('xyz',degrees=True).round(2),'%.2f'%round(time.monotonic()-self.t0,2))
    def pause(self,t):self.e.advance(round(125*t))

def stack(lab,f='scarf',yaw=0,a=0,w=58,d=11,h=2,s=.7,x=90,y=50,dx=0.,dy=0.):
    xc=-110; yc=25; zt=44 if f=='scarf' else 86
    parts=[make('base',xc,yc)]
    if f!='scarf':parts.append(make('scarf',xc,yc,44.1))
    parts.append(make(f,x,y,phi=yaw));lab.start(parts)
    r=rz(a*DEG)@frame(-X,-Z);p=tool(np.array([x+dx,y+dy,center[f]]),r,d-edge(w));b=p+np.array([xc-x-dx,yc-y-dy,zt+h]);
    print('case',f,yaw,a,w,d,h,dx,dy);lab.log('initial'); lab.jaw(w+15);lab.move([p+Z*115,p+Z*40,p],r);lab.jaw(w-3);lab.log('close');lab.move([p+Z*45,p+Z*148],r);lab.log('lift');lab.move([b+Z*76,b+Z*25],r);lab.log('carry');lab.move([b+Z*12,b],r,s);lab.log('place');lab.jaw(w+16);lab.log('release');lab.move([b+Z*60,b+Z*130],r);lab.log('done');lab.log('support',-2)

if __name__=='__main__':
 np.set_printoptions(precision=2,suppress=True)
 with Env(engine='isaac',quality='off') as e:
    lab=Lab(e)
    for c in [('scarf',0,90,58,11),('scarf',0,0,75,11),('earmuffs',0,0,57,9),('hat',0,0,50,12),('pompom',0,0,46,12),('scarf',0,90,58,11,7),('scarf',30,120,58,13,3,.6,90,50,1,1),('scarf',30,30,75,11,3,.6,90,50,1,1),('earmuffs',30,30,57,9,3,.6,90,50,1,1),('hat',30,30,50,12,3,.6,90,50,1,1),('pompom',30,30,46,12,3,.6,90,50,1,1)]:
        try:stack(lab,*c)
        except Exception as ex:print(type(ex).__name__,ex)
