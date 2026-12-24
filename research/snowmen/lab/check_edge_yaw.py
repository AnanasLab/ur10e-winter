"""One diagnostic using the recorded yaw as a label. Never consumed by the policy."""
from vis import *
import csv,re
from agent import seated
cv.setNumThreads(1)
first=(Path(S)/'runs/edge.log').read_text()
m=re.search(r'initial (\d+) hat \[([^\]]+)\] yaw (\S+)',first)
c=np.fromstring(m[2],sep=' '); yaw=float(m[3]); assert c.shape==(3,)
results=[]
for j in range(int(m[1]),39):
    cams,label=load('repeat/122/'+str(j))
    d=check(cams,'hat',c,rz(yaw*DEG)); observed=bool(seated(d));err=np.linalg.norm(d[0])
    f,p,r=label[8];assert f=='hat' and np.linalg.norm(p-c)<2
    az=np.arctan2(r[1,0],r[0,0])/DEG
    tmp=check(cams,'hat',c,rz(az*DEG)) # change angle only
    results.append([j,d[2],round(yaw,3),round(az,3),round(np.linalg.norm(p-c),3),round(err,3),observed,round(np.linalg.norm(tmp[0]),3),bool(seated(tmp))])
assert [z[6] for z in results]==[True]*21+[False]*4
with open(Path(S)/'evidence/edge.csv','w') as stream:
    w=csv.writer(stream); w.writerow('frame views planned_deg measured_deg true_offset_mm estimated_mm accepted using_true_yaw_mm accepted_true_yaw'.split()); w.writerows(results)
print('using the recorded angle:',sum(z[8] for z in results),'of',len(results));print('start',results[0]);print('end',results[-1]);print('max true',max(z[4] for z in results))
