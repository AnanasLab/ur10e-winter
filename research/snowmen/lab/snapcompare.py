from snaptest import *
for p in sorted((s/'runs').glob('snapshot-1797684*'))[:2]:
 obs=np.load(p/'obs.npz'); cams=[];print(p.name)
 for k in ['wrist','shoulder_down','left','right']:
  a=cv.imread(str(p/(k+'.png')));cams.append(v.View(k,a[:,:,::-1].copy(),dict(K=obs['K'+k],T_base_camera=v.TABLE@obs[k])))
 # Localize screw rims near expected positions using medians of both snapshots' measurements solely for visualisation
 ref=np.array([[21,114,0],[-24,114,0],[22,-111,0],[-23,-111,0],[238,-53,24]])
 obsright=np.array([[-50,96,0],[-88,94,0],[-45,-133,0],[-86,-131,0],[150,-70,24]])
 print('approx image shifts at screws then base:',(cams[-1].uv(obsright)-cams[-1].uv(ref)).round(1))
 for cc in (cams,cams[:3]):
  print('cams',len(cc));c,e=v.find(cc);print('centres',np.round(c,1),'extra',np.round(e,1))
  for pt in c+e:
   if np.linalg.norm(pt-[57,-13])<36:print('head candidate fit',v.fit(cc,np.r_[pt,26.]))
  for xy in [[57,-13],[-58,-11]]: print('local',v.fit(cc,np.r_[xy,26.]))
 for cam in cams:
  # Inspect highlights within a 60 mm radius at head, body
  y,x=np.mgrid[-60:60,-60:60];r2=x*x+y*y
  print(cam.key,end=' ')
  for xx,yy in ((57,-13),(-58,-11)):
   img=cam.grid(np.stack((x+xx,y+yy,np.full_like(x,26)),axis=2).astype('f'));g=img[:,:,0]*.63+img[:,:,1]*.37
   print('core/outer saturated',np.round([np.mean(g[r2<20**2]>247),np.mean(g[(r2>32**2)&(r2<58**2)]>247)],2),end=' ')
  print()
