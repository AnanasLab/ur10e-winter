from pathlib import Path
import sys
from backends.stand.virtual import sandbox,Virtual
from backends.stand.servo import Servo,register
from sorbonne_control.control import HOME
with sandbox(Path(sys.argv[1])) as io:
    v=Virtual(io)
    q=v.stationary()
    print("URSim start",q,flush=True)
    s=Servo()
    try:
        for goal in [q+[0,0,0,0,0,.02],q]:
            s.prepare(v.stationary(),v.pos,goal)
            r=s.execute(v.connect,v.pos,lambda:None,lambda r:None)
            print("at rest",r['q'],s.samples,s.n,s.peak,flush=True)
    finally:s.close()
