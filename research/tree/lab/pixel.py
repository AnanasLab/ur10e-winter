from exposure import *
from vision import mask,find_gifts

def study():
    xx=[];mods=[(1,1,0),(1,.72,.08),(1,1.22,-.08),(1.2,1,0),(.80,1,0)]
    for i in seeds[::4]:
        o,truth=load(i,('left','right'));t=treetop(o)
        pts=np.array([v[:2,3]for k,d,v in truth]);sid=[scan(i,s,o)for s in (-1,1)]
        for s,z in zip((-1,1),sid):
            v=View(z,'wrist').top();a=v[(X*s>.025)&(X*s<.615)&(abs(Y)<.241)]
            xx.append(np.percentile(a,[2,15,50,80,97,99,99.9],axis=0))
            for k,f in enumerate(mods):
                b=transform(v,f);det=find_gifts(b,t,s)
                for p,d,y,area in det:
                    e=norm(pts[:-1]-p,axis=1).min()
                    if e>.03:
                        col=b[(X-p[0])**2+(Y-p[1])**2<.024**2].astype('f')
                        print('fp',i,k,s,mm(p),mm(d),round(e*1000),np.median(col,axis=0).astype(int).tolist(),int(np.std(col.mean(1))),int(np.std(col-col.mean(1,keepdims=True),axis=0).mean()))
    print('ranges of rgb quantiles',np.percentile(xx,[0,50,100],axis=0).round(0).tolist())
if __name__=='__main__':study()
