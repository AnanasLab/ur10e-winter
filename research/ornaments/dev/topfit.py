from photo import *
from vision import warm,grid,lookup,direction

def evidence_top(views):
    candidates = grid(.035,.008,.001)+[-.272,-.012,.596]
    scores=[]
    for c in views:
        v,off=c.crop(candidates[::8],145)
        if not v.size:continue
        a=np.arctan2(c.o[1]+.012,c.o[0]+.272)+np.pi/2
        z=np.arange(.002,.044,.002)
        contour=(.0135-.14*z)[:,None]*direction(a)
        outline=np.concatenate([Z*z[:,None]+s*contour for s in [-1,1]])
        inside=outline*[.6,.6,1]
        outside=outline*[1.45,1.45,1]
        gold=warm(v)
        edges=cv2.GaussianBlur(cv2.Canny(v,30,65).astype('f')/110,(5,5),.95)
        uv=lambda d:c.project(candidates[:,None,:]+d)-off
        scores.append((c.name, (lookup(gold,uv(inside))-lookup(gold,uv(outside))).mean(1),lookup(edges,uv(outline)).mean(1)))
    return candidates,scores

if __name__=='__main__':
 for gain,gamma in [([1]*3,1),([.76]*3,1),([1.13,1.04,.91],.90),([.86,.97,1.12],1.16),([1.2,.95,.8],.86)]:
    x=[]
    for i in range(17,29):
        o,R,S=read(i);views=transform(o,gain,gamma);c,parts=evidence_top(views);gt=R['leader'][:3,3]+Z*.596
        score=np.array([v[1:] for v in parts]);ds=np.linalg.norm(c-gt,axis=1)*1e3
        errors=[]
        for a,b in [(1,1),(.5,1),(0,1),(0,1.75),(1.2,1)]:
            conf=a*score[:,0]+b*score[:,1]
            val=conf.sum(0) if b==1 else np.maximum(conf,0).prod(0)
            j=val.argmax();errors.append(ds[j])
            if a==1 and ds[j]>2.5:
                print(i,gain,'true est',gt,c[j], 'names',[v[0] for v in parts], 'true',score[:,:,ds.argmin()].round(2).tolist(),'false',score[:,:,j].round(2).tolist())
        x.append(errors)
    print(gain, np.percentile(x,[50,90,100],0).round(2).tolist())
