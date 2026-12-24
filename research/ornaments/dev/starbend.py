from stargrid import *
src=Path('dev/starspace.py').read_text().split('if __name__==')[0]
fails=json.loads(Path('dev/starfails.json').read_bytes())
samples=[(np.array([x,y,.108]),a,np.array([t,-.012,.596]),[]) for x,y,a,t in fails]+[scene(514)]
if __name__=='__main__':
 src1=src.replace('(.18,.070,0,.082,.22)','(.14,.060,0,.064,.135)')
 exec(src1)
 for i,s in enumerate(samples):
  p,a,t,c=s; xb=[];y=[]
  for da in [0,.03,.07,-.04,-.08]:
   yaw=np.arange(-80,82,2);z=direction(a+da);r=grasp(np.broadcast_to(np.cross(Z,z),(len(yaw),3)), -np.cos(np.deg2rad(yaw))[:,None]*Z-np.sin(np.deg2rad(yaw))[:,None]*z); arm=ik(p-r@offset(.03),r);good=valid(arm);safe=np.array([good[j] and not blocked(q,.064,q,.029) for j,q in enumerate(arm)])
   y.append((da, list(map(int,(yaw[safe].min(),yaw[safe].max()))) if np.any(safe) else 'x'))
  print('s',i,p[:2].round(3),round(a,2),'options',y,flush=True)
