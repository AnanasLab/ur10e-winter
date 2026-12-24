"""Saved Isaac observations only. Reconstruct the profile version target at the table's edge."""
import os,sys,pathlib,re,json
S=pathlib.Path(os.environ['S'])
sys.path.insert(0,str(S/'versions/profile'))
import arm,vision,plan,agent
from vis import load
import numpy as np
import cv2 as cv
cv.setNumThreads(1)
root=S/'runs/repeat/122'
last=max(int(q.name) for q in root.iterdir() if q.name.isdigit())
lines=(S/'runs/repeat122.log').read_text().splitlines()
logmoves=[s for s in lines if s.startswith('move ')]
# Each closed-loop movement uses a fresh exposure plus one or two new
# exposures after an insertion. Re-run the unmodified chooser on these images.
import asyncio,contextlib,io
class Recorder:
    def __init__(self):self.slow=False;self.idx=-1;self.action=0;self.env=self;self.o={};self.first=-1
    def observe(self):return self.o
    async def execute(self,m):
        i=self.action;self.action+=1
        assert logmoves[i]=='move '+str(m),(self.idx,logmoves[i],m)
        if m.insert and m.p.f=='hat' and self.first<0:self.first=self.idx+1
        batch=lines[lines.index(logmoves[i])+1:lines.index(logmoves[i+1])] if i+1<len(logmoves) else lines[lines.index(logmoves[i])+1:]
        return 'no grip' not in batch
    async def fresh(self,delay=.06):
        self.idx+=1
        if delay>=.5 and self.idx>0:self.idx=last
        if self.idx>0 and .2<=delay<.5:
            # After the first camera delay, the previous image might not have the
            # requested capture time. Match the retained 'seat' frame below.
            q=1 if self.action and self.action in skip else 0
            self.idx+=q
        self.o=dict(time=self.idx,q=arm.Q0)
        if self.idx>last:raise agent.Stop('end')
        return load('repeat/122/'+str(self.idx))[0]

# Determine the source index of each scan from the recorded text. In lab/trial.py
# each gripper command and each transfer logs a line, as does each observation.
ind=-1;seq=[]
for j,line in enumerate(lines):
    if line.startswith('debug '):ind+=1
    if line.startswith('scan '):seq.append(ind)
    if line.startswith('move '):
        nxt=next(k for k in range(j+1,len(lines)) if lines[k].startswith(('stage ', 'seat ', 'no grip')))
        ind-=3 if lines[nxt]=='no grip' else 4
print('scan indices',seq)
skip=set(i+1 for i in range(len(seq)-1) if seq[i+1]-seq[i]==3)
print('extra exposures',skip)
bot=Recorder(); b=agent.Builder(bot)
try:
    with contextlib.redirect_stdout(io.StringIO()) as buff:
        asyncio.run(b.build())
except (AssertionError,agent.Stop) as e:
    print('stopped at',bot.idx, str(e))
finally:b.planner.guard.close()
print('captured',bot.action,'plans,',len(b.confirmed),'confirmations')
assert len(b.confirmed)>=2
f,c,r=b.confirmed[1]; print('initial', bot.first,f,c,'yaw',np.arctan2(r[1,0],r[0,0])/arm.DEG)
assert f=='hat' and abs(c[0]+593.6)<.06 and abs(c[1]+196.3)<.06
ref=S/'runs/submission/200/project'
for mod,func in [('agent','seated'),('vision','check')]:
    def source(p):return (p/(mod+'.py')).read_text().split('def '+func+'(')[1].split('\n\nclass ')[0].split('\n\ndef ')[0].strip()
    assert source(S/'versions/profile')==source(ref)
res=json.loads((root/'result.json').read_text());print('continuous since',res['completed_s']['base1'])
v=[]
for i in range(bot.first,last+1):
    cams,_=load('repeat/122/'+str(i));out=vision.check(cams,f,c,r)
    if out is None: print(i,'no fit');continue
    d,frac,n=out;ok=bool(agent.seated(out));v.append(ok)
    print(i,ok,n,np.round(d,3), round(np.linalg.norm(d),3), round(float(frac),3))
print('views',len(v),'accepted',sum(v),'final',v[-1]);assert not v[-1]
