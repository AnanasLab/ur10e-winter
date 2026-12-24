"""One real-time reference stream. Planning runs on another guard instance."""
import numpy as np
from sorbonne_control.control import DT, decelerate
from .jog import executor
from .servo import Servo, feedback, jaw_goal, GAPS, validate_path, require
from .channel import Channel
from .sweep import Envelope



class Planner(Servo):
    def __init__(self):
        super().__init__()
        self.g = self.controller.guard = Envelope(self.g)

    def plan(self, q, pos, cmd):
        if 'q_target' not in cmd:
            timed = validate_path(cmd['q'],cmd['t'],cmd.get('expected_start'),q)
            dest = timed[-1][1]
        else:
            timed = None
            dest = np.asarray(cmd['q_target'],float)
        self.g.plan_arm(lambda: self.prepare(q,pos,dest,timed))
        return self.initial.copy(), self.goals, self.g.interval


class Dual(Planner):
    def reset(self,x):
        self.initial = x.copy()
        self.g.interval = None
        super().reset(x)
        self.hold()

    def hold(self):
        self.goals = self.controller.x[None,:].copy()
        self.n = self.rest = 0

    def begin_arm(self, r, job):
        x, goals, interval = job['plan'].result()
        if max(abs(x[:6]-r['q'])) >= .001:
            raise ValueError('Stale measured start')
        if interval is None and (self.jaw or self.hw.pos!=job['pos']):
            raise ValueError('Trajectory needs the original fixed jaw')
        self.g.interval = interval
        self.controller.reset(x)
        self.initial = x
        self.goals = goals
        self.n = self.rest = 0
        self.arm = job
        self.started = r['t']
        self.stopping = False

    def begin_jaw(self, r, job):
        if self.arm and self.g.interval is None:
            raise ValueError('No verified clearance for concurrent jaw motion')
        pos = self.hw.pos
        goal = jaw_goal(job['goal'], pos)
        if self.hw.contact and goal>=pos:
            goal = pos
        if not self.arm:
            x = feedback(r['q'],pos)
            y = feedback(r['q'],goal)
            issue = self.g.guard.path(x,y)
            if issue:
                raise ValueError(issue)
            self.g.interval = tuple(sorted((x[6],y[6])))
        self.goal = goal
        self.jaw = job

    def arm_tick(self, r):
        if not self.arm:
            return
        if self.arm['cancel'].is_set() and not self.stopping:
            c = self.controller
            x, v = c.x.copy(), c.v.copy()
            braking = []
            while True:
                v = decelerate(v)
                x = x + v*DT
                braking.append(x)
                if not v.any():
                    break
            self.n = self.rest = 0
            self.goals = np.array(braking)
            self.started = r['t']
            self.stopping = True
        require(r['t']-self.started <= len(self.goals)*DT+2., 'No convergence')
        if self.n<len(self.goals):
            return
        arrived = max(abs(r['q']-self.goals[-1,:6]))<.001 and max(abs(r['v']))<.001
        self.rest = self.rest+1 if arrived else 0
        if self.rest>=4:
            self.events.append(('arrival',dict(q=r['q'], target=self.goals[-1,:6],
                    ticks=self.n, samples=self.samples, peak_tcp_m_s=self.peak,
                    peak_dq=self.peak_dq, peak_error_rad=self.peak_error, t=r['t'])))
            self.finish(self.arm, 'canceled' if self.stopping else 'succeeded')
            self.arm = None
            self.hold()

    def jaw_tick(self,r,confirmed):
        if not self.jaw or self.channel.since is not None:
            return
        pos = self.hw.pos
        if confirmed:
            self.events.append(('jaw',dict(target=self.channel.request[1], pos=pos,
                               width=GAPS[pos],contact=self.hw.contact,t=r['t'])))
        if self.jaw['cancel'].is_set():
            self.finish(self.jaw, 'canceled')
        elif (abs(self.goal-pos)<=1 or
              (confirmed and (self.hw.contact or self.channel.request[1]==self.goal))):
            self.finish(self.jaw, 'succeeded')
        else:
            self.channel.send(r['t'],pos,int(np.clip(self.goal,pos-45,pos+45)))
            return
        self.jaw = None

    def tick(self, r, age):
        self.watch()
        confirmed = self.channel.read(r,self.hw)
        if not self.channel.ready:
            return ()
        if self.jaw and self.hw.pos!=self.prev:
            self.events.append(('feedback',dict(t=r['t'],pos=self.hw.pos,
                        dq=r['v'],q=r['q'],width=GAPS[self.hw.pos])))
        self.prev=self.hw.pos
        self.arm_tick(r)
        self.jaw_tick(r,confirmed)
        if not self.arm and not self.jaw:
            self.g.interval = None
            self.controller.reset(feedback(self.controller.x[:6], self.hw.pos))
            self.hold()
        for job in self.fetch():
            try:
                if job['cancel'].is_set():
                    self.finish(job,'canceled')
                    continue
                self.deadline(job)
                if job['channel']=='arm':
                    self.begin_arm(r,job)
                else:
                    self.begin_jaw(r,job)
                    self.jaw_tick(r,False)
            except ValueError as exc:
                self.finish(job,'rejected',str(exc))
        return () if self.arm or self.jaw else None

    def session(self, hw, watch, update, fetch, finish, deadline, events):
        self.channel = Channel()
        self.prev = hw.pos
        self.hw, self.watch = hw, watch
        self.fetch, self.finish, self.deadline = fetch, finish, deadline
        self.events = events
        self.arm = self.jaw = None
        self.samples = 0
        self.peak = self.peak_dq = 0.
        failure = []
        def observe(r):
            self.samples += 1
            self.peak = max(self.peak,r['speed'])
            self.peak_dq = max(self.peak_dq,max(abs(r['v'])))
            update(r)
        def control(r, age):
            try:
                return self.tick(r,age)
            except Exception as exc:
                failure.append(exc)
                return None
        r = executor.session(hw.connect, hw.pos, control, lambda *a:None,
                             planner=self, observe=observe, jaw=self.channel)
        if failure:
            raise failure[0]
        return r

    def drive(self, x, dq, keys, *, deadline, publish):
        # The aperture is handled by the product bound, not a velocity setpoint.
        x[6] = self.controller.x[6]
        return super().drive(x,dq,keys,deadline=deadline,publish=publish)
