"""Evaluate secondary maxima around strong detections on saved RGB. No motion."""
from near import np,cv,load,heat,peaks,agent,vision,S
import sys

def extra(cams,verbose=False):
 orig=vision.find(cams);x,y,pts,a,b=heat(cams)
 if not orig:return []
 nearest=np.min([(x-p[0])**2+(y-p[1])**2 for p in orig],axis=0)
 e=b.copy();e[nearest<37**2]=0
 z=peaks(e)
 iy,ix=np.where((z==cv.dilate(z,np.ones((25,25),np.uint8))) & (z>10.2) & (nearest>52**2) & (nearest<85**2))
 res=[]
 for i,j in sorted(zip(iy,ix),key=lambda p:-z[p]):
    p=pts[i,j]
    if np.any(abs(p[:2])>[642,266]) or any(np.linalg.norm(c[:2]-p[:2])<49 for c,q,s in res):continue
    q=vision.fit(cams,p);res.append((p,q,z[i,j]))
 return res

def go(i):
 cams,lab=load(i);u=extra(cams)
 if not u:return
 found=agent.Builder(None).scan(cams)
 for p,q,s in u:
    dist,idx=min((np.linalg.norm(c[:2]-p[:2]),j) for j,(f,c,r) in enumerate(lab));f,c,r=lab[idx]
    prior=min((np.linalg.norm(a.xy-c[:2]) for a in found),default=1000)
    print(i,'s=%.1f'%s,p[:2],f,round(dist),'old',round(prior),q,'xy',round(np.linalg.norm(q.xy-c[:2]),1) if q else '-')
if __name__=='__main__':
 for x in sys.argv[1:]: go(x if '/' in x else int(x))
