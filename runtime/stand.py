"""One owner of the station. Only validated numeric requests cross the worker pipe."""
import math
import time
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

import numpy as np
from backends.stand.servo import feedback, register, GAPS, require
from backends.stand.dual import Dual, Planner
from sorbonne_control.control import HOME, DT, target
from backends.stand.stream import Stream
from rig import profile, extrinsics

from sdk import specification
from sorbonne_control.environment import DEADLINE_S, next_policy_time

PROFILE = profile()
_SPEC = specification()
_MAX_OPENING = _SPEC["gripper"]["opening_m"][1]


def observation(rows, cameras, start, now, width):
    r = rows["state"]
    images = {k: rows[k]["rgb"] for k in cameras}
    depth = {k: rows[k]["depth"] for k in cameras if "depth" in rows[k]}
    camera_info = {
        k: dict(size=PROFILE[k]["size"], depth_size=PROFILE[k]["depth_size"],
                K=PROFILE[k]["K"], D=PROFILE[k]["D"],
                depth_scale=PROFILE[k]["depth_scale"],
                depth_aligned_to_rgb=PROFILE[k]["depth_aligned_to_rgb"],
                T_base_camera=rows[k]["T_base_camera"])
        for k in depth
    }
    first = rows[cameras[0]] if cameras else None
    frames = {k: dict(K=PROFILE[k]["K"], D=PROFILE[k]["D"], T_base_camera=rows[k]["T_base_camera"],
                      age=now-rows[k]["t"], q_image=rows[k]["q_image"],
                      seq=rows[k].get("seq",rows[k]["t"]),
                      capture=rows[k]["t"]-start) for k in cameras}
    return dict(time=now-start, tick=int((now-start)/DT), frames=frames,
                q=np.asarray(r["q"]), dq=np.asarray(r["v"]), gripper_width=width,
                images=images, depth=depth, camera_info=camera_info, image=first["rgb"] if first else None,
                image_age=now-first["t"] if first else None,
                q_image=first["q_image"] if first else None, motion_blocked=False)


class Rejected(ValueError):
    pass


class Proxy:
    def __init__(self, hw, cameras, limit, log, render=None):
        self.hw, self.cameras, self.log = hw, cameras, log
        self.render = render
        self.virtual = render is not None
        self.start = time.monotonic()
        self.limit = limit
        # Episode time starts only after verified arrival and fresh frames.
        self.until = math.inf
        self.closed = Event()
        self.pending = {}
        self.termination = "finished"
        self.missed_deadlines = 0
        self.terminal_obs = None
        self.terminal_pending = False
        self.step_info = {}
        self.lock = Lock()
        self.ids = {}
        self.active = {}
        self.events = []
        self.retiring = None
        self.alive = lambda: True
        self.servo = Dual()
        self.planner = Planner()
        self.pool = ThreadPoolExecutor(1)
        hw.watch = self.watch

    def return_home(self, q):
        """Organizer-only, after dispatch confirmation. Never issue a jaw target."""
        hw, pos = self.hw, self.hw.pos
        cmd = dict(q_target=HOME[:6].copy())
        plan = self.pool.submit(self.planner.plan, q.copy(), pos, cmd)
        plan.result()  # Validate the full path and stops before starting the servo.
        fresh = hw.stationary()
        require(not hw.contact and hw.pos == pos, "Jaw changed before home")
        require(max(abs(fresh-q)) < .001, "Stale measured start")
        jobs = [dict(channel="arm", plan=plan, pos=pos, cancel=Event())]
        events = []
        def finish(job, status, reason=""):
            require(status == "succeeded", reason or "Home interrupted")
        def watch():
            self.watch()
            require(not hw.contact and hw.pos == pos, "Jaw changed during home")
        watch()
        self.log("home", q=q, target=cmd["q_target"], pos=pos)
        self.servo.session(hw, watch, self.update, lambda: [jobs.pop()] if jobs else [],
                           finish, lambda job:None, events)
        # The servo has acknowledged its stop. Let residual motion decay
        # before the stricter 100-sample idle check and the first jaw query.
        if not self.virtual and hasattr(hw, "wait_home_rest"):
            hw.wait_home_rest(self.log, after_move=True)
        arrived = hw.stationary()
        watch()
        require(not jobs and max(abs(arrived-HOME[:6])) < .002, "No measured home arrival")
        require(not self.servo.g.guard.path(feedback(arrived,pos),feedback(arrived,pos)),
                "Invalid home configuration")
        self.log("home_arrival", q=arrived, pos=pos, events=events)
        return arrived

    def initialize(self):
        q = self.hw.stationary()
        require(not self.hw.contact, "Empty gripper required before start")
        x = feedback(q, self.hw.pos)
        require(not self.servo.g.path(x, x), "Invalid starting configuration")
        arm_moved = max(abs(q-HOME[:6])) >= .002
        if arm_moved:
            q = self.return_home(q)
        if not self.virtual and hasattr(self.hw, "prepare_home"):
            q = self.hw.prepare_home(q, self.servo.g.guard, self.log, arm_moved=arm_moved)
        self.settle(q)
        self.start = time.monotonic()
        self.until = self.start + self.limit
        self.log("start", q=q, pos=self.hw.pos, width=GAPS[self.hw.pos])

    def watch(self):
        if self.closed.is_set() or not self.alive():
            raise RuntimeError("Participant disconnected")
        if time.monotonic() >= self.until:
            raise TimeoutError("Episode timeout")
        self.hw.check()


    def update(self, row):
        self.state = row

    def settle(self, q):
        self.state = dict(q=q, v=np.zeros(6))
        if self.virtual:
            stamp = time.monotonic()
            rgb = self.render(feedback(q, self.hw.pos))
            self.frames = {k: dict(t=stamp, rgb=rgb[k], q_image=q, T_base_camera=extrinsics(q,k))
                           for k in self.cameras}
        elif self.cameras:
            # Wait for an exposure following arrival, including each camera's delay.
            stamp = time.monotonic()
            while min(self.hw.check()[k]["t"] for k in self.cameras) < stamp:
                self.watch()
                time.sleep(.005)

    def snapshot(self):
        rows = dict(self.frames, state=self.state) if self.virtual else self.hw.check()
        # POS 0..5 estimates slightly over 140 mm. Bound only the public
        # observation; feedback checks and event logs keep the measured gap.
        width = min(GAPS[self.hw.pos], _MAX_OPENING)
        obs = observation(rows, self.cameras, self.start, time.monotonic(), width)
        obs["motion_blocked"] = self.servo.controller.blocked
        return obs

    def observe(self, after=-1, timeout=5):
        end = time.monotonic() + min(5., float(timeout))
        while True:
            if self.closed.is_set() or time.monotonic() > min(end, self.until):
                raise TimeoutError("No fresh observation")
            obs = self.snapshot()
            if obs["tick"] > after:
                return obs
            time.sleep(.002)

    def check_deadline(self, cmd):
        deadline = cmd.get("deadline")
        if deadline is not None and (not math.isfinite(deadline) or time.monotonic()-self.start > deadline):
            raise Rejected("stale")

    def submit(self, args):
        key = args['id']
        if not isinstance(key,str) or not key or len(key)>64 or len(self.ids)>=4096:
            raise RuntimeError("Invalid id or command budget exceeded")
        if key in self.ids:
            return True
        channel = args['channel']
        row = self.ids[key] = dict(id=key, start=time.monotonic()-self.start, status="pending", reason="")
        try:
            if channel not in ("arm","gripper") or args.get("replace") is not None or channel in self.active:
                raise Rejected("Channel busy or replacement unsupported")
            self.check_deadline(args)
            job = dict(channel=channel, id=key, deadline=args.get('deadline'), cancel=Event(),
                       pos=self.hw.pos, request=args)
            if channel == 'arm':
                job['plan'] = self.pool.submit(self.planner.plan,self.state['q'].copy(),self.hw.pos,args)
            else:
                job['goal'] = register(args['width'])
            self.active[channel] = self.pending[channel] = job
        except (ValueError,TypeError,KeyError) as e:
            row.update(status="rejected",reason=str(e))
        return True

    def call(self,op,**args):
        if op=='observe':
            return self.observe(**args)
        with self.lock:
            if op=='status':
                return self.ids[args['id']].copy()
            if op!='send' or self.closed.is_set():
                raise RuntimeError("Station unavailable")
            if 'cancel' in args:
                for job in self.active.values():
                    if job['id']==args['cancel'] and not (self.retiring and job is self.retiring[0]):
                        job['cancel'].set()
                        self.ids[job['id']]['status']='canceling'
                        return True
                return False
            return self.submit(args)

    def publish(self, job, status, reason):
        self.active.pop(job['channel'])
        row = self.ids[job['id']]
        row.update(status=status, reason=reason, end=time.monotonic()-self.start)
        self.events.append(('status',row.copy()))

    def complete(self, job, status, reason=''):
        with self.lock:
            if len(self.active) == 1:
                # The final acknowledgement also promises a stopped controller
                # and a fresh exposure. Keep its channel reserved until settle.
                self.retiring = (job, status, reason)
            else:
                self.publish(job, status, reason)

    def deadline(self,job):
        self.check_deadline(job)
        if 'plan' in job:
            _,goals,_ = job['plan'].result()
            if time.monotonic()+len(goals)*DT >= self.until:
                raise Rejected("Insufficient episode time")

    def fetch(self):
        # No waiting on a planner or participant while streaming servoj.
        jobs = []
        with self.lock:
            if self.retiring:
                return jobs
            for channel in ('arm','gripper'):
                job = self.pending.get(channel)
                if job is None or ('plan' in job and not job['plan'].done()):
                    continue
                self.pending.pop(channel)
                self.ids[job['id']]['status'] = 'running'
                self.events.append(('command',dict(request=job['request'])))
                jobs.append(job)
        return jobs

    def cycle(self):
        hw = self.hw
        self.watch()
        q = hw.stationary()
        require(max(abs(q-self.state["q"])) < .002, "Unexpected stand motion")
        self.watch()
        try:
            r = self.servo.session(hw,self.watch,self.update,self.fetch,self.complete,
                                   self.deadline,self.events)
            self.settle(r['q'])
            with self.lock:
                if self.retiring:
                    self.publish(*self.retiring)
                    self.retiring = None
        finally:
            for event, details in self.events:
                self.log(event, **details)
            self.events.clear()

    def interact(self, proc):
        job = proc.pool.submit(proc.interact, self)
        self.alive = lambda: not job.done() and proc.p.poll() is None
        while not job.done():
            if time.monotonic() >= self.until:
                raise TimeoutError("Episode timeout")
            self.hw.check()
            with self.lock:
                ready = any('plan' not in j or j['plan'].done() for j in self.pending.values())
            if ready:
                self.cycle()
            else:
                time.sleep(.003)
        job.result()
        require(not self.active, "Unawaited command")

    def policy(self, proc, gym=False):
        """One inference at a time. Never wait for its result inside the servo."""
        self.alive = lambda: proc.p.poll() is None
        self.reference = None
        pending = None
        obs = None
        next_frame = self.start
        done = False

        def infer(frame, sent):
            cmd = proc.infer(frame)
            return cmd, time.monotonic()-sent

        def poll():
            nonlocal pending, obs, next_frame, done
            if self.closed.is_set() or not self.alive():
                raise RuntimeError("Participant disconnected")
            self.hw.check()
            now = time.monotonic()
            if now >= self.until:
                done = True
                self.termination = "time_limit"
                return None
            if pending is not None:
                if not pending.done():
                    return self.reference
                cmd, latency = pending.result()
                pending = None
                row = dict(t=obs["time"],q=obs["q"],dq=obs["dq"],
                           width=obs["gripper_width"],latency=latency,request=cmd,
                           motion_blocked=obs["motion_blocked"])
                self.events.append(("decision",row))
                next_frame = next_policy_time(self.start, now)
                c = self.servo.controller
                self.step_info = dict(accepted=latency<=DEADLINE_S,latency=latency,
                                      motion_blocked=c.blocked,reason='late' if latency>DEADLINE_S else c.why)
                if latency > DEADLINE_S:
                    self.missed_deadlines += 1
                    row.update(rejected="timeout")
                elif cmd.get("finish"):
                    done = True
                    return None
                else:
                    # Validate again at the adapter boundary. The two axes of
                    # the command become visible to the servo together.
                    q = target(cmd["q_target"],cmd["gripper_width"])[:6].copy()
                    self.reference = q, register(cmd["gripper_width"])
                    row.update(accepted=now-self.start)
            if now >= next_frame:
                obs = self.snapshot()
                if gym and self.step_info:
                    obs['_transition'] = (0.,False,False,self.step_info)
                pending = proc.pool.submit(infer,obs,time.monotonic())
            return self.reference

        try:
            # Empty policies must not start a motion session. Poll the first
            # decision before programming the arm, while checking the feed.
            while self.reference is None:
                if poll() is not None:
                    break
                if done:
                    return
                time.sleep(.002)
            q = self.hw.stationary()
            require(max(abs(q-self.state["q"])) < .002, "Unexpected stand motion")
            self.watch()
            r = Stream(self).session(poll)
            self.state = r
        finally:
            self.terminal_pending = pending is not None and not pending.done()
            for event, details in self.events:
                self.log(event, **details)
            self.events.clear()

    def close(self):
        self.closed.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.planner.close()
        self.servo.close()

    def run(self, proc, mode):
        try:
            self.alive = lambda: proc.p.poll() is None
            self.initialize()
            with (nullcontext() if self.virtual else self.hw.observer.attempt_video(self.cameras)):
                if mode=='async':
                    self.interact(proc)
                else:
                    self.policy(proc, gym=mode=="gym")
                    self.terminal_obs = self.snapshot()
            return dict(q=self.state["q"],gripper_width=GAPS[self.hw.pos],
                        commands=list(self.ids.values()), elapsed=time.monotonic()-self.start,
                        termination=self.termination,missed_deadlines=self.missed_deadlines)
        finally:
            self.close()
