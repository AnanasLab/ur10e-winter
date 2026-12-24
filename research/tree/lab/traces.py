from data import *
from pairs import obs
from agent import mm, norm
from watch import sample
out=[]
for arg in sys.argv[1:]:
 tag,i,j=arg.split('/');j=int(j);d=obs(tag,i,j);y=d['obs'];z=obs(tag,i,j-1);x=z['obs'];o=obs(tag,i,0)['obs']
 pts=np.array([v[:2,3]for k,d,v in d['eval']]);old=np.array([v[:2,3]for k,d,v in z['eval']]);new=norm(pts[:-1]-old[:-1],axis=1).argmax();c=pts[-1];s=int(np.sign(old[new,0]))
 print(arg,new,mm(pts[new]),mm(c));v,h=np.mgrid[-.20:.21:.001,0:.34:.001];grid=np.dstack((c[0]+h*s,c[1]+v))
 im=[]
 for name in ['left' if s>0 else 'right','wrist']:
    a,b,w=[sample(View(l,name),grid) for l in (o,x,y)];f=changes(a,w)*.75+.25*changes(b,w) if name!='wrist' else cv.absdiff(b,w).max(2)/255
    mask=np.stack([f]*3,-1);mask=np.uint8(np.clip(255*mask,0,255));
    for k,p in enumerate(pts[:-1]):
        if (p[0]-c[0])*s<-.025 or norm(p-c)>.28:continue
        for m in ([w,mask] if name!='wrist' else [w]):
            uv=mm((p-c)*[s,1]+[0,.2]);col=(255,100,10) if k==new else (180,50,180);cv.drawMarker(m,uv,col,0,18,1);cv.circle(m,uv,52,col,1)
    im.extend([w,mask]if name!='wrist'else[w])
 out.append(np.hstack(im))
cv.imwrite('lab/t.jpg',np.vstack(out)[:,:,::-1],[1,95])
