from checkviews import *
exec(open('dev/checkverify.py').read().split('for name,k,idx')[0])
for name,k,idx,near,d,dz,p,r,start,after in samples(sys.argv[1:] or ['spruce','holly','arch','pine','sprig','berries','fir','cones']):
 if not near or idx>2:continue
 values=np.array([per_view(s,v,p,r) for s,v in zip(start,after)])
 z=np.array([np.linalg.norm((c.o-p)[:2])/np.linalg.norm(c.o-p) for c in after]);vis=np.array([(np.linalg.norm(c.project(p)-c.project(p-Z*(p[2]-r)))*np.linalg.norm(c.o-p)/(r*c.K[0,0])) for c in after]);
 # upper/lower hemispheres seen from cameras with useful parallax
 gl=np.clip(z/.76,0,1);sc=np.maximum(0,values[:,3]);angle=(np.arccos(z)*180/np.pi)
 print(name,'ok' if d<.01 else 'no',int(r*2000),int(max(sc*gl)*100),'min',np.round(values[:,3],2).tolist(),'angle',np.rint(angle).astype(int).tolist(),'parallax',np.round(vis,1).tolist())
