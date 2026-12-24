"""Winter position and trajectory adapter to the Sorbonne 125 Hz executor."""
import math
import numpy as np
from sorbonne_control.control import DT, target, poses, PROFILE, PATH_SPEED, PATH_ACCEL
from sorbonne_control.environment import plan, validate_path
from sorbonne.model import gap
from .jog.motion import Planner, feedback
from .jog import executor

# Same envelope as the stand reference adapter, including measured-state checks.
MAX_RATE = PROFILE.joint_speed
MAX_ACCEL = PROFILE.joint_accel
AT_REST = .001
TRACKING_ERROR_RAD = .032
GAPS = np.array([gap(poses(feedback(np.zeros(6),i))) for i in range(256)])


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def register(width):
    if not math.isfinite(width) or not 0 <= width <= .14:
        raise ValueError("Invalid jaw width")
    return int(np.argmin(abs(GAPS-width)))


OPEN_REGISTER = register(.14)


def jaw_goal(goal, pos):
    # The public aperture saturates at 140 mm. A request for the fully
    # open register must not close an already more open jaw (e.g. POS=2).
    # Resolve at dispatch against live feedback, never an in-flight target.
    if goal == OPEN_REGISTER and GAPS[pos] >= .14:
        return pos
    return goal


class Servo(Planner):
    def prepare(self, q, pos, destination, timed=None):
        self.initial = feedback(q,pos)
        self.reset(self.initial)
        target(destination,0.)
        distance = max(abs(q-destination))
        duration = max(.25, PATH_SPEED*distance/MAX_RATE, math.sqrt(PATH_ACCEL*distance/MAX_ACCEL))
        # An untimed target can take longer to satisfy the TCP speed constraint.
        while True:
            if duration>420 and timed is None:
                raise ValueError("Destination too far")
            points = timed if timed is not None else [(duration,destination,0.)]
            try:
                velocities = plan(self.controller,points,hold_jaw=True)
                break
            except ValueError as exc:
                if timed is not None or not str(exc).startswith("Speed or acceleration"):
                    raise
                duration *= 1.6
        u=np.asarray(velocities)
        self.goals = self.initial + np.cumsum(u,axis=0)*DT
        self.n=0
        self.rest=0
        self.peak_error=0.
        self.samples=0
        self.peak=0.
        self.reached=False

    def reset(self,x):
        self.peak_error = 0.
        require(max(abs(x-self.initial))<.001,"Start changed")
        require(not self.g.path(x,self.initial),"Measured start blocked")
        super().reset(self.initial)

    def drive(self, x, dq, keys, *, deadline, publish):
        c = self.controller
        y = self.goals[min(self.n,len(self.goals)-1)]
        u = (y-c.x)/DT
        # The first measured pose may differ slightly from the planning snapshot.
        error = max(abs(c.x-x))
        self.peak_error = max(self.peak_error, error)
        require(error <= TRACKING_ERROR_RAD, f"Tracking error {error:.6f} rad")
        issue = (c.braking_path(x,np.r_[dq,0.]) or self.g.path(x,y)
                 or c.check_step(c.x,c.v,u))
        require(not issue, issue)
        goal=y[:6].copy()
        if not publish(goal,deadline=deadline):
            raise TimeoutError("Missed servo deadline")
        c.x=y.copy()
        c.v=u
        self.n+=1
        return goal

    def execute(self, connect, pos, watch, update):
        def observe(r):
            self.samples+=1
            self.peak=max(r["speed"],self.peak)
            update(r)
        failure = []
        def control(r, age):
            try:
                watch()
            except Exception as exc:
                # The executor sends the exit bit and verifies rest before
                # acknowledging a cancellation to the worker.
                failure.append(exc)
                return None
            if age>len(self.goals)*DT+2.:
                raise TimeoutError("No convergence")
            if self.n>=len(self.goals):
                ok=(max(abs(r['q']-self.goals[-1,:6]))<AT_REST and max(abs(r['v']))<.001)
                self.rest = self.rest+1 if ok else 0
                if self.rest>=4:
                    self.reached=True
                    return None
            return ()
        r=executor.session(connect,pos,control,lambda *a:None,planner=self,observe=observe)
        if failure:
            raise failure[0]
        require(self.reached and max(abs(r['q']-self.goals[-1,:6]))<.002,
                "No measured arrival")
        return r
