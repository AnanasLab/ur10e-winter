from pathlib import Path
import sys
import numpy as np
from backends.stand.channel import Channel
from backends.stand.virtual import sandbox,Virtual
from backends.stand.servo import Servo
from backends.stand.jog import executor
with sandbox(Path(sys.argv[1])) as io:
    hw=Virtual(io)
    q=hw.stationary()
    s=Servo()
    goal=q.copy()
    goal[5]+=.04
    s.prepare(q,hw.pos,goal,[(1.6,goal,0.)])
    ch=Channel()
    hist=[]
    def control(r, age):
        if not hist or r["jaw"]!=hist[-1]:
            print(round(age,3),r["jaw"], r["v"][5],flush=True)
            hist.append(r["jaw"])
        ch.read(r,hw)
        if ch.ready and not ch.request[0]:
            ch.send(r["t"],hw.pos,181)
        if age>3 or (s.n>=len(s.goals)+50 and ch.since is None):
            return None
        return ()
    try:
        executor.session(hw.connect,hw.pos,control,lambda *a:None,planner=s,jaw=ch)
        assert hw.pos==181
    finally:
        s.close()
