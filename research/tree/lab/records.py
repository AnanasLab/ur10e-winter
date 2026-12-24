"""Cache masks at the SDK cameras from saved Isaac snapshots for validating tracking."""
from data import *
import agent as ag,vision
from checktrack import steps
from numpy.linalg import norm
from contextlib import redirect_stdout
from io import StringIO

def loadsamples(batchs):
    previous=None
    for tag,start,o,y,v,u,idx,truth,source,goal in steps(batchs):
        if tag[:2]!=previous:
            previous=tag[:2];base={s:ag.side_map(start,s)for s in (-1,1)}
        side=1 if source[0]>0 else -1;cx=ag.treetop(o);cy=ag.treetop(y)
        if cx is None or cy is None:continue
        items=ag.look(o,cx,side)
        if not items:continue
        gift=min(items,key=lambda b:norm(source-b[0]));r=ag.size(gift)
        with redirect_stdout(StringIO()):found,slip=ag.recheck(o,y,cy,side,items,source,goal)
        now={s:ag.side_map(y,s) for s in (-1,1)}; old={s:ag.side_map(o,s) for s in now}
        masks={s:tuple(m.astype('uint8')for m in (changes(base[s],now[s]),changes(old[s],now[s]),changed(old[s],now[s])))for s in now}
        yield (tag,cx,cy,side,goal,r,slip,masks,v,u,idx,truth[idx][0])

if __name__=='__main__':
 import gzip
 with gzip.open(T/'lab'/'tracks.pkl.gz','wb',compresslevel=2)as f:
    for i,rec in enumerate(loadsamples(sys.argv[1:])):
        pickle.dump(rec,f);print(i,rec[0])
