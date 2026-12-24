from topfit import *
for gain,gamma in [([1]*3,1),([.76]*3,1),([1.13,1.04,.91],.90),([.86,.97,1.12],1.16),([1.2,.95,.8],.86)]:
    x=[];err=[];low=[]
    for i in range(17,29):
        o,R,S=read(i);views=transform(o,gain,gamma);c,parts=evidence_top(views);gt=R['leader'][:3,3]+Z*.596
        score=np.array([v[1:] for v in parts]);ds=np.linalg.norm(c-gt,axis=1)*1e3
        errors=[]
        for a,b in [(1,0),(.5,0),(0,0),(.5,.2),(.5,.3)]:
            conf=a*score[:,0]+score[:,1]
            val=conf[-2:].sum(0)+b*conf[:-2].sum(0)
            j=val.argmax();errors.append(ds[j])
            if a==.5 and b==0:low.append([val[j],min(conf[-2:,j])]);err.append([i,ds[j],c[j]])
        x.append(errors)
    print(gain, np.percentile(x,[50,90,100],0).round(2).tolist(),np.min(low,axis=0).round(2),'miss',[(i,x.round(3)) for i,d,x in err if d>2])
