"""Winter ornaments: observe, plan, close, check, carry, release, verify."""
import numpy as np
from vision import cameras, find_star, crown, Z
from planner import star_plan, rest

class Player:
    def __init__(self):
        self.step=None
        self.phase="start"
        self.note=None

    def __call__(self,obs):
        self.o=obs
        if self.step is None:self.step=self.play()
        return next(self.step,{"finish":True})

    def go(self,q,w,grip=False):
        t=self.o["time"]
        while True:
            yield q,w
            o=self.o
            done=np.max(abs(q-o["q"]))<.0004 and np.max(abs(o["dq"]))<.002
            if done and (grip or (w==0 and o["time"]-t>.95) or abs(o["gripper_width"]-w)<.0008):return True
            if o["time"]-t>6 or (o["motion_blocked"] and np.max(abs(o["dq"]))<.003):return False

    def fresh(self):
        t=self.o["time"]
        while min(f["capture"] for f in self.o["frames"].values())<t:
            if self.o["time"]-t>1.5:break
            yield self.o["q"], self.o["gripper_width"]
        return cameras(self.o)

    def play(self):
        self.phase="observe"
        views=cameras(self.o)
        top=crown(views)
        yield self.o["q"],.064
        p,a=find_star(views)
        self.note=(p,a,top)
        yield self.o["q"],.064
        path=star_plan(self.o["q"],p,a,top)
        if path is not None:
            for i,(q,w) in enumerate(path):
                self.phase=f"star{i}"
                if not (yield from self.go(q,0 if w<.04 else w,i>=4 and i<13)):return
        self.phase="done"
        yield from self.fresh()

policy = Player()
