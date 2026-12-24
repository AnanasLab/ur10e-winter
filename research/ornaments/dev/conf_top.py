from topfit import *
from vision import star_heat,star_maps,star_score
for gain,gamma in [([1]*3,1),([.76]*3,1),([1.13,1.04,.91],.90),([.86,.97,1.12],1.16)]:
    z=[]
    for i in range(17,29):
        o,R,S=read(i);views=transform(o,gain,gamma);c,parts=evidence_top(views);gt=R['leader'][:3,3]+Z*.596
        score=np.array([v[1:] for v in parts]);conf=score[:,1]+.5*score[:,0];val=conf[-2:].sum(0)+.3*conf[:-2].sum(0)
        j=val.argmax();top=c[j];x,s=star_heat(views);p,a=find_star(views);maps=star_maps(views,x[s.argmax()]);w=star_score(maps,np.array([[p[0]-.0015,p[1],a]]),False)
        z.append([min(conf[-2:,j]),val[j],np.linalg.norm(top-gt)*1000,s.max(),w[0]])
    print(gain, np.percentile(z,[0,50,100],0).round(2).tolist(),flush=True)
