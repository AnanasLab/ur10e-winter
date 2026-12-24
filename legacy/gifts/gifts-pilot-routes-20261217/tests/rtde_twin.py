"""Pair an isolated URSim with fresh colour images and MuJoCo contact physics.

Run on Linux from the GiftsSim root. Only virtual_controller.sh creates the two
containers in a network-free namespace. The host never opens a control socket.
A file in their shared output directory streams URSim *measured* q and qd.
The test replaces camera exposures and finger registers, not actor commands.
"""

from pathlib import Path
import argparse
import json
import struct
import subprocess
import sys
import time
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
SAMPLE = struct.Struct("=13d")
KEYS = ("OBJ", "POS", "PRE", "COU")


def write_npz(path, **values):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **values)
    tmp.replace(path)


def take(path):
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    path.unlink()
    return data


def call(action, **data):
    base = Path("/report")
    write_npz(base / "request.npz", action=action, **data)
    deadline = time.monotonic() + 45
    reply = base / "reply.npz"
    while not reply.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("No physics response during " + action)
        time.sleep(0.002)
    r = take(reply)
    if "error" in r:
        raise RuntimeError(str(r["error"]))
    return r


def controller_session(api, fingers, loopback, dashboard):
    """This half is only called inside virtual_controller's isolated client."""
    loopback()
    import rtde_state
    from station import Session, Pilot, Actor, session
    from arm import HOME

    root = Path("/report")
    cfg = call("begin")
    opt = SimpleNamespace(moves=int(cfg["moves"]), seconds=420.0)
    fingers.state.update(POS=226, PRE=226)
    stream = None
    original_read = rtde_state._read
    original_grip = api.grip.run_station

    def ready():
        loopback()
        if "RUNNING" not in dashboard("robotmode").upper():
            raise RuntimeError("URSim not running")

    def read(file):
        code, data = original_read(file)
        if stream and code == b"U" and len(data) == rtde_state.DATA.size:
            stream.write(SAMPLE.pack(*rtde_state.DATA.unpack(data)[1:14]))
        return code, data

    def expose(cameras, stamp):
        images = call("capture")
        return images, dict.fromkeys(images, time.monotonic())

    def registers(reply):
        return {k: int(reply[k]) for k in KEYS}

    def grip(robot, q, n, prev, **kwargs):
        # Compute the reply at the stationary pose before the short transaction.
        answer = registers(call("fingers", q=q, n=n, prev=prev))

        def reply(target):
            if target != n:
                raise ValueError("Unexpected register request")
            return answer

        fingers.respond = reply
        try:
            return original_grip(robot, q, n, prev, **kwargs)
        finally:
            fingers.respond = None

    def update(st):
        latest = root / "registers.json"
        if latest.exists():
            st.update(json.loads(latest.read_text()))

    def move(block, holding=None):
        nonlocal stream
        name = str(call("motion", holding=bool(holding), phase=block["phase"])["basename"])
        try:
            with (root / name).open("ab", buffering=0) as dest:
                stream = dest
                fingers.feedback = update if holding else None
                try:
                    return original_move(block, holding=holding)
                finally:
                    stream = None
                    fingers.feedback = None
        finally:
            # On interrupted motion sample the actual settled endpoint too.
            end = api.driver.state(idle=False)
            result = call("settle", q=end["q"], target=block["q"][-1])
            fingers.state.update(registers(result))

    api.driver.ready = ready
    api.grip.run_station = grip
    rtde_state._read = read
    pilot = Pilot(threaded=False)
    pilot.planner.arm.guard.stand_margin = 0.003
    job = Session(root / "session")
    actor = Actor(pilot.planner.arm, job.log, devices=api)
    original_move = actor.robot.move
    actor.robot.move = move
    cameras = SimpleNamespace(
        rings=dict.fromkeys(("left", "right", "wrist", "shoulder_down")), errors={}
    )
    missing = str(cfg.get("missing", ""))
    if missing:
        cameras.rings.pop(missing)
        cameras.errors[missing] = "unavailable"
    try:
        session(opt, job, pilot, actor, cameras, exposure=expose)
        q = actor.position()
        call(
            "finish",
            estimated=len(pilot.world.bases),
            moves=pilot.world.moves,
            home_error=float(np.max(abs(q - HOME))),
            wall=time.monotonic() - job.t0,
        )
    finally:
        pilot.close()


def interpolate(a, b, when):
    # Cubic Hermite through positions and angular velocities at RTDE timestamps.
    t = b[0] - a[0]
    u = (when - a[0]) / t
    return (
        a[1:7]
        + (3 - 2 * u) * u * u * (b[1:7] - a[1:7])
        + t * u * (1 - u) * ((1 - u) * a[7:13] - u * b[7:13])
    )


def read_record(f):
    # The controller appends records concurrently. A read can stop at a
    # file-system page boundary in the middle of an append. Re-read that
    # same prefix on the next pass, without duplicating complete samples.
    raw = f.read(SAMPLE.size)
    if len(raw) != SAMPLE.size:
        if raw:
            f.seek(-len(raw), 1)
        return None
    return np.asarray(SAMPLE.unpack(raw))


class Stream:
    def __init__(self, twin, root, name, holding, phase):
        from sorbonne_control.control import target

        self.twin = twin
        self.e = e = twin.env
        self.holding = holding
        self.phase = phase
        self.root = root
        self.feedback = root / "registers.json"
        self.feedback.unlink(missing_ok=True)
        file = root / name
        file.touch(exist_ok=False)
        self.f = file.open("rb", buffering=0)
        self.first = self.prev = None
        self.max_gap = self.max_backlog = 0.0
        self.ticks = self.loss = self.samples = 0
        self.failed = False
        self.sent = None
        self.end = target(e.controller.x[:6], min(0.14, twin.gaps[twin.registers["PRE"]]))[6]
        e.cancel()

    def advance(self, q):
        from sorbonne_control.control import DT, SPEED, ACC, approach

        e = self.e
        c = e.controller
        step = (q - c.x[:6]) / DT
        u = 0.0
        if self.holding and not e.scene.pinched:
            want = approach(np.array([max(0.0, self.end - c.x[6])]), SPEED[6], ACC[6])[0]
            u = c.v[6] + np.clip(want - c.v[6], -DT * ACC[6], DT * ACC[6])
        e.path.append(np.r_[step, u])
        e.advance()
        if e.blocked:
            raise RuntimeError("Physics guard " + c.why)
        if self.holding:
            self.loss = 0 if e.scene.pinched else self.loss + 1
            if self.loss > 15 and not self.failed:
                self.failed = True
                self.twin.dropped += 1
            self.publish()
        self.ticks += 1
        self.twin.servo_samples += 1

    def publish(self):
        t = self.twin
        width = self.e.observe()["gripper_width"]
        pos = int(np.argmin(abs(t.gaps - width)))
        contact = not self.failed and width > t.gaps[t.registers["PRE"]] + 0.0005
        t.registers.update(POS=pos, OBJ=2 if contact else 3, COU=5 if contact else 0)
        if (pos, contact) != self.sent:
            data = {k: int(t.registers[k]) for k in KEYS}
            tmp = self.feedback.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(self.feedback)
            self.sent = (pos, contact)

    def drain(self):
        from sorbonne_control.control import DT

        while True:
            v = read_record(self.f)
            if v is None:
                return
            if self.prev is None:
                self.first = self.prev = v
                self.initial = self.e.controller.x[:6] - v[1:7]
                self.start = time.monotonic()
                if np.max(abs(self.initial)) > 0.002:
                    raise RuntimeError("Discontinuity before motion " + str(self.initial))
            elif v[0] > self.prev[0]:
                self.max_gap = max(self.max_gap, v[0] - self.prev[0])
                while (self.ticks + 1) * DT <= v[0] - self.first[0] + 1e-8:
                    dt = (self.ticks + 1) * DT
                    q = interpolate(self.prev, v, self.first[0] + dt)
                    self.advance(q + self.initial * max(0.0, 1 - dt / 0.08))
                self.prev = v
                self.max_backlog = max(
                    self.max_backlog, time.monotonic() - self.start - (v[0] - self.first[0])
                )
            self.samples += 1

    def settle(self, q, target):
        self.drain()
        # The client has closed its stream before requesting settle.
        with self.f:
            if self.f.read(1):
                raise IOError("Incomplete final RTDE sample")
        if self.samples < 2:
            raise ValueError("No RTDE trajectory in block")
        # Preserve the last static observation instead of rounding the time down.
        gap = abs(self.e.controller.x[:6] - q).max()
        if gap > 0.002:
            raise RuntimeError(f"Missing endpoint {gap:.6f} rad")
        self.advance(q)
        self.advance(q)
        self.e.advance(8)
        if self.holding:
            self.publish()
        report = dict(
            phase=self.phase,
            samples=self.samples,
            ticks=self.ticks,
            max_gap=self.max_gap,
            backlog=self.max_backlog,
            loss=self.failed,
            alignment=float(abs(self.initial).max()),
            last_interval=float(gap),
            target_error=float(abs(q - target).max()),
        )
        print("Measured", json.dumps(report), flush=True)
        return report


def host(e, opt, child):
    from sorbonne_control.gifts import Gifts
    from sorbonne_control.runner import encode
    from sorbonne_control.control import DT
    from train.render import plain_materials
    from stand_twin import Twin

    root = opt.out
    task = Gifts(seed=opt.seed)
    plain_materials(task.props(), opt.seed)
    e.capture_enabled = False
    e.reset(task.props())
    task.attach(e)
    twin = Twin(e, task, opt)
    motion = None
    reports = []
    req = root / "request.npz"
    reply = root / "reply.npz"
    stop = time.monotonic() + 710
    while time.monotonic() < stop:
        if not req.exists():
            if child.poll() is not None:
                raise RuntimeError("Controller client stopped with status " + str(child.returncode))
            if motion:
                motion.drain()
            time.sleep(0.002 if motion else 0.008)
            continue
        data = take(req)
        action = str(data.pop("action"))
        twin.mark = time.monotonic()
        if action == "begin":
            write_npz(reply, moves=opt.moves, missing=opt.missing or "")
        elif action == "capture":
            views, _ = twin.exposure(twin, 0)
            write_npz(reply, **views)
        elif action == "motion":
            name = f"motion-{len(reports):03d}.bin"
            motion = Stream(twin, root, name, bool(data["holding"]), str(data["phase"]))
            write_npz(reply, basename=name)
        elif action == "finish":
            result = task.finish(e)
            result.update({k: v.item() for k, v in data.items()})
            result.update(
                views=twin.number,
                engine="mujoco",
                contacts=e.contact_events,
                rotate_drop=opt.rotate_drop,
                missing=opt.missing,
                light=opt.light,
                px=opt.px,
                servo_samples=twin.servo_samples,
                drop_signals=twin.dropped,
                blocks=reports,
                physics_seconds=result["stop_tick"] * DT,
            )
            (root / "result.json").write_text(encode(result))
            print(
                "TEST", opt.seed, task.mode, result["score"], result["moves"], result["wall"], flush=True
            )
            write_npz(reply, done=True)
            return
        else:
            if action == "fingers":
                twin.run_station(twin, data["q"], int(data["n"]), int(data["prev"]))
            elif action == "settle":
                reports.append(motion.settle(data["q"], data["target"]))
                motion = None
            else:
                raise ValueError(action)
            write_npz(reply, **{k: twin.registers[k] for k in KEYS})
    raise TimeoutError("Isolated trial deadline")


def main():
    from sorbonne_control import Env

    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("--moves", type=int, default=0)
    p.add_argument("--missing", choices=["wrist", "shoulder_down", "left", "right"])
    p.add_argument("--rotate-drop", action="store_true")
    p.add_argument("--light", action="store_true")
    p.add_argument("--px", type=float, default=0.0)
    opt = p.parse_args()
    opt.fixture = False
    if opt.out.exists():
        p.error("Expected a new output directory")
    with Env(engine="mujoco", quality="fast") as e:
        command = ["bash", str(HERE / "virtual_controller.sh"), str(opt.out), "measured"]
        child = subprocess.Popen(command)
        try:
            host(e, opt, child)
        except BaseException as exc:
            if opt.out.exists() and child.poll() is None:
                write_npz(opt.out / "reply.npz", error=str(exc))
            raise
        finally:
            status = child.wait(timeout=130)
        if status:
            raise RuntimeError(f"Virtual controller exited with {status}")


if __name__ == "__main__":
    main()
