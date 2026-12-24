from bench import *
from pathlib import Path
from rig import extrinsics,profile
from PIL import Image
S=Path(os.environ['S']);rig=profile(); inv=np.linalg.inv(TABLE)

def survey(lab):
 rng=np.random.default_rng(349);e=lab.e
 for i in range(12):
    good=i%2==0; parts=[];poses=[]
    for j in range(6):
        x,y=(-370+350*(j%3)+rng.uniform(-65,65), -130+240*(j//3)+rng.uniform(-55,55))
        yaw=rng.uniform(-180,180,3)
        tilt=0; d=np.zeros(2) if good else (rz(yaw[0]*DEG)@X)[:2]*8
        sub=[make('base',x,y,phi=yaw[0])]
        if j<5:sub.append(make('scarf',x+d[0]*(j>=3),y+d[1]*(j>=3),44.1+9*((not good) and j>=3),phi=yaw[1]))
        if j<3:sub.append(make(['hat','earmuffs','pompom'][(i+j)%3],x+d[0],y+d[1],86.1+9*(not good),phi=yaw[2]))
        for s in sub:s['name']=s['name'][:-1]+str(j)
        parts.extend(sub)
    lab.start(parts); e.capture_enabled=False;lab.pause(.36);e.capture_enabled=True;lab.pause(.4);o=e.observe()
    u=S/'standing'/str(i);u.mkdir(parents=True,exist_ok=True)
    for k,rgb in o['images'].items(): Image.fromarray(rgb).save(u/(k+'.png'),compress_level=1)
    p=np.array([inv@e.scene.truth['objects'][s['name']]['pose'] for s in parts]);np.savez(u/'label.npz',p=p,forms=[s['form'] for s in parts])
    np.savez(u/'obs.npz',q=o['q_image'],**{k:inv@extrinsics(o['q_image'],k) for k in o['images']},**{'K'+k:rig[k]['K'] for k in o['images']})
    print('survey',i,round(time.monotonic()-lab.t0,2),(p[:,2,3]*1000).round(1))
if __name__=='__main__':
 with Env(engine='isaac',camera_hz=2) as e:survey(Lab(e))
