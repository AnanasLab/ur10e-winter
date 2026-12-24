"""One continuous servo session for gym/policy, with measured independent fingers."""
from copy import copy
import numpy as np

from .channel import Channel
from .jog import executor
from .servo import feedback, GAPS, jaw_goal, require, AT_REST, TRACKING_ERROR_RAD
from sorbonne_control.control import PROFILE, decelerate, jac
from sorbonne_control.environment import LinearArmTarget


def follow(c, proposal, x, dq):
    """Feed rate from measured lag, without clipping the target or resetting v.

    Estimate how far the reference will lead the encoders across the transport
    reaction and servo lookahead, at current measured velocity. Interpolate
    between acceleration-limited braking and the requested tick so that the
    lead fits the existing servo lookahead at the profile speed. This estimate
    never replaces the measured trip, collision, speed or braking checks.
    """
    dt = c.reaction_s + executor.LOOKAHEAD_S
    lead = min(TRACKING_ERROR_RAD, PROFILE.joint_speed * executor.LOOKAHEAD_S)
    projected = c.x[:6] - x[:6] + dt * (proposal.v[:6] - dq)
    linear = jac(c.frames)[:3]
    tcp = linear @ projected
    reach = PROFILE.tcp_speed * executor.LOOKAHEAD_S
    if np.all(abs(projected) <= lead) and tcp @ tcp <= reach**2:
        return proposal
    brake = decelerate(c.v)
    change = proposal.v - brake
    delta = dt * change[:6]
    active = (abs(projected)>lead) & (delta!=0)
    blend = 1.
    if np.any(active):
        start = projected[active] - delta[active]
        blend = np.min((np.sign(delta[active])*lead - start) / delta[active])
    # Intersect the same interval with the linearized TCP displacement ball.
    d = linear @ delta
    if tcp @ tcp > reach**2 and tcp @ d > 0:
        origin = tcp - d
        a, b = d @ d, d @ origin
        discr = b*b - a*(origin @ origin - reach**2)
        blend = min(blend, (np.sqrt(max(0.,discr)) - b) / a)
    governed = copy(c)
    governed.commit(brake + np.clip(blend,0.,1.) * change)
    return governed


class Stream:
    """The simulation's Controller.step generates the reference every 8 ms.

    Only the real adapter needs the measured-arm checks and an envelope over
    the current Robotiq transaction. A new finger target replaces all unsent
    steps, but a transaction already on the wire must first be acknowledged.
    """
    def __init__(self, proxy):
        self.proxy = proxy
        self.hw = proxy.hw
        self.c = proxy.servo.controller
        self.channel = Channel()
        self.events = proxy.events
        self.samples = 0
        self.peak = self.peak_dq = self.error = 0.
        self.arrived = None
        self.prev = self.hw.pos

    @property
    def why(self):
        return self.c.why

    def reset(self, x):
        self.c.guard.interval = None
        self.c.reset(x)
        self.arm_target = LinearArmTarget(self.c.x[:6])

    def observe(self, r):
        self.samples += 1
        self.peak = max(self.peak, r['speed'])
        self.peak_dq = max(self.peak_dq, max(abs(r['v'])))
        self.proxy.update(r)

    def tick(self, r):
        confirmed = self.channel.read(r, self.hw)
        pos = self.hw.pos
        if pos != self.prev:
            self.events.append(('feedback',dict(t=r['t'],pos=pos,
                dq=r['v'],q=r['q'],width=GAPS[pos])))
            self.prev = pos
        if confirmed:
            self.events.append(('jaw',dict(target=self.channel.request[1], pos=pos,
                width=GAPS[pos], contact=self.hw.contact, t=r['t'])))
        if not self.channel.ready:
            return

        dest, _ = self.proxy.reference
        if (self.arrived is None or not np.array_equal(self.arrived, dest)):
            if max(abs(r['q']-dest))<AT_REST and max(abs(r['v']))<AT_REST:
                self.events.append(('arrival',dict(q=r['q'],target=dest,
                    samples=self.samples,peak_tcp_m_s=self.peak,peak_dq=self.peak_dq,
                    peak_error_rad=self.error,t=r['t'])))
                self.arrived = dest
            else:
                self.arrived = None

    def drive(self, x, dq, command, *, deadline, publish):
        # x carries the starting finger register. Use live feedback instead.
        c = self.c
        pos = self.hw.pos
        x = feedback(x[:6],pos)
        c.x[6] = x[6]
        error = max(abs(c.x-x))
        self.error = max(self.error,error)
        if error > TRACKING_ERROR_RAD:
            self.events.append(('tracking_fault',dict(x=x[:6],t=self.proxy.state['t'],
                                    dq=dq, reference=c.x[:6], velocity=c.v[:6], error=error)))
        require(error <= TRACKING_ERROR_RAD, f"Tracking error {error:.6f} rad")
        measured = np.r_[dq,0.]
        guard = c.guard
        in_flight = self.channel.since is not None
        if in_flight:
            _, end, start = self.channel.request
            guard.interval = self.span(pos,start,end)
        else:
            guard.interval = None
        # The measured state must admit a complete stop with any fingers
        # already in motion, even while the worker is late or disconnected.
        issue = c.braking_path(x, measured)
        require(not issue, issue)

        dest, goal = command
        goal = jaw_goal(goal, pos)
        if not self.channel.ready:
            dest = c.x[:6]
        step = None
        if (self.channel.ready and not in_flight and abs(goal-pos)>1
                and not (self.hw.contact and goal>=pos)):
            step = int(np.clip(goal,pos-45,pos+45))
            guard.interval = self.span(pos,step)
        proposal = copy(c)
        # Recheck the new aperture across both measured and commanded stops.
        issue = c.braking_path(x,measured) if step is not None else ''
        if not issue:
            # Only advance on servo ticks that can consume a policy command.
            ref = self.arm_target.advance(dest) if self.channel.ready else c.x[:6]
            proposal.step(np.r_[ref,x[6]], deadline=deadline)
            if not proposal.why:
                proposal = follow(c,proposal,x,dq)
            issue = proposal.why or guard.path(x,proposal.x)
        if issue:
            if step is not None:
                guard.interval = None
                step = None
            proposal = copy(c)
            proposal.brake(issue)
        issue = guard.path(x,proposal.x) or c.check_step(c.x,c.v,proposal.v)
        require(not issue,issue)
        if step is not None:
            self.channel.send(self.proxy.state['t'],pos,step)
        q = proposal.x[:6].copy()
        if not publish(q,deadline=deadline):
            if deadline is None:
                raise TimeoutError("Missed servo deadline")
            raise TimeoutError(
                f"Missed servo deadline (опоздание {(executor.now()-deadline)*1000:.2f} мс)"
            )
        if proposal.why != c.why:
            self.events.append(('motion',dict(blocked=proposal.blocked,reason=proposal.why,
                                              t=self.proxy.state['t'],target=dest)))
        c.commit(proposal.v,proposal.why)
        return q

    @staticmethod
    def span(*registers):
        from sorbonne.model import angle
        values = [angle(p) for p in registers]
        return min(values),max(values)

    def session(self, next_reference):
        failure = []
        def control(r, age):
            try:
                self.tick(r)
                return next_reference()
            except Exception as exc:
                failure.append(exc)
                return None
        r = executor.session(self.hw.connect, self.hw.pos, control, lambda *a: None,
                             planner=self, observe=self.observe, jaw=self.channel)
        if failure:
            raise failure[0]
        self.events.append(('stopped',dict(q=r['q'], t=r['t'], samples=self.samples,
            peak_tcp_m_s=self.peak,peak_dq=self.peak_dq,peak_error_rad=self.error)))
        return r
