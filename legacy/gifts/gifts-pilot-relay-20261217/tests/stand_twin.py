"""Run the stand decision loop and the actual sampled joint blocks in the twin.

No hardware package or remote endpoint is used. The test adapter emulates
register feedback from finger travel and interrupted contact in the physics
backend. This is a separate diagnostic, not an official simulator score.
"""

from pathlib import Path
import sys, time, argparse, socket
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sorbonne_control import Env
from sorbonne_control.control import DT, target, approach, SPEED, ACC
from sorbonne_control.gifts import Gifts
from sorbonne_control.runner import encode
from arm import HOME
from sorbonne.model import fk, last, gap
from pilot import Pilot
from station import Actor, session, Session, FIXTURES, folder_observation


def no_controller(*args, **kw):
    raise RuntimeError("Offline stand test has no hardware connection")


class Twin:
    simulation = True
    SPEED = 12

    def __init__(self, e, task, opt):
        self.env = e
        self.task = task
        self.opt = opt
        self.rng = np.random.default_rng(task.seed + 781)
        self.gaps = np.array([gap(last(fk(HOME, float(i)))) for i in range(256)])
        self.registers = dict(
            ACT=1, STA=3, FLT=0, GTO=1, OBJ=3, PRE=226, POS=226, COU=0, SPE=12, FOR=0
        )
        self.api = SimpleNamespace(driver=self, grip=self, gaps=self.gaps, home={}, flow=None)
        self.rings = {k: None for k in ("left", "right", "shoulder_down", "wrist")}
        self.missing = getattr(opt, "missing", None)
        if self.missing:
            self.rings.pop(self.missing)
        self.errors = {self.missing: "unavailable"} if self.missing else {}
        self.offset = None
        self.start = time.monotonic()
        self.decision_cost = 0.0
        self.mark = time.monotonic()
        self.number = 0
        self.dropped = 0
        self.servo_samples = 0
        self.max_err = 0.0

    def measured_objects(self):
        from sorbonne_control.gifts import INV

        return {k: INV @ v["pose"] for k, v in self.env.scene.truth["objects"].items()}

    def charge(self):
        # Charge policy calculations while excluding renderer and integration overhead.
        duration = time.monotonic() - self.mark
        if duration >= DT:
            self.decision_cost += duration
            self.env.advance(round(duration / DT))
        self.mark = time.monotonic()

    def clock(self):
        return self.env.tick * DT + time.monotonic() - self.mark

    def pause(self, t):
        self.charge()
        self.env.advance(round(t / DT))
        self.mark = time.monotonic()

    def exposure(self, cameras, stamp):
        self.charge()
        self.number += 1
        e = self.env
        if self.opt.fixture:
            if self.number > 1:
                return {}, {}
            images = folder_observation(FIXTURES / self.task.mode)[0]
            e.advance(26)
        else:
            e.capture_enabled = True
            e.advance(e.lag + 18)
            e.capture_enabled = False
            images = e.observe()["images"]
        if self.missing:
            images.pop(self.missing, None)
        if self.opt.rotate_drop:
            names = tuple(sorted(images))
            images.pop(names[(self.number - 1) % len(names)])
        if self.opt.light or self.opt.px:
            from robustness import altered

            images = {
                k: altered(v, self.rng, self.opt.px, self.opt.light) for k, v in images.items()
            }
        if getattr(self.opt, "measure", False):
            # Evaluation data lives outside the policy observation and journal.
            p = self.opt.out / str(self.task.seed) / "measure.jsonl"
            with p.open("a") as f:
                f.write(
                    encode(dict(view=self.number, tick=e.tick, objects=self.measured_objects()))
                    + "\n"
                )
        self.mark = time.monotonic()
        return images, {k: e.tick * DT for k in images}

    def ready(self):
        pass

    def Driver(self, home, watch, report):
        self.report = report
        return self

    def state(self):
        return dict(q=self.env.observe()["q"])

    def verify(self, r, q, offset):
        pass

    def sample_state(self, robot, q):
        self.pause(0.06)
        return self.registers.copy()

    def run_station(self, robot, q, n, prev, **flags):
        e = self.env
        self.pause(0.13)
        commanded = min(0.14, self.gaps[n])
        e.set_target(q, commanded)
        for k in range(230):
            e.advance()
            if k >= 35 and np.max(abs(e.controller.v)) < 1e-6:
                break
        e.stop()
        e.advance(14)
        gap = e.observe()["gripper_width"]
        pos = int(np.argmin(np.abs(self.gaps - gap)))
        held = n > prev and gap > commanded + 0.0005
        self.registers.update(POS=pos, PRE=n, OBJ=2 if held else 3, COU=5 if held else 0)
        self.mark = time.monotonic()
        return self.registers.copy()

    def move(self, b, holding=None):
        self.charge()
        e = self.env
        path = b["q"]
        if abs(path[0] - e.controller.x[:6]).max() > 0.002:
            raise ValueError("Measured start does not match the stand programme")
        # These are the same 8 ms samples that flow.script interpolates into
        # 2 ms commands. The twin applies four 2 ms physics substeps.
        speeds = np.diff(path, axis=0) / DT
        e.cancel()
        lost = 0
        end = target(path[0], min(0.14, self.gaps[self.registers["PRE"]]))[6]
        follow = holding and getattr(self.opt, "follow", False)
        for speed in np.vstack([speeds, np.zeros(6)]):
            # Compare two contact models. The baseline holds the gap at first
            # contact. In the other mode the independent drive remains commanded
            # towards the same target register if contact opens during transit.
            u = 0.0
            if follow and not e.scene.pinched:
                goal = max(0.0, end - e.controller.x[6])
                want = approach(np.array([goal]), SPEED[6], ACC[6])[0]
                v = e.controller.v[6]
                u = v + np.clip(want - v, -DT * ACC[6], DT * ACC[6])
            e.path.append(np.r_[speed, u])
            e.advance()
            self.servo_samples += 1
            if e.blocked:
                raise ValueError("Controller blocked " + e.controller.why)
            if holding:
                lost = 0 if e.scene.pinched else lost + 1
                if lost > 15:
                    e.cancel()
                    e.stop()
                    self.dropped += 1
                    self.mark = time.monotonic()
                    self.run_station(
                        self, self.state()["q"], self.registers["PRE"], self.registers["POS"]
                    )
                    raise ValueError("_FAIL_LOAD")
        e.advance(30)
        if follow:
            width = e.observe()["gripper_width"]
            pos = int(np.argmin(abs(self.gaps - width)))
            self.registers.update(
                POS=pos, OBJ=2 if width > self.gaps[self.registers["PRE"]] + 0.0005 else 3
            )
        residual = abs(e.controller.x[:6] - path[-1]).max()
        self.max_err = max(self.max_err, float(residual))
        self.mark = time.monotonic()


class Report(Session):
    def frames(self, images, times, q, number):
        if self.keep_frames:
            super().frames(images, times, q, number)


def run(e, opt, seed):
    density = getattr(opt, "density", None)
    task = Gifts(seed=seed, **({"density": (density, density)} if density is not None else {}))
    if opt.raster:
        from train.render import plain_materials

        plain_materials(task.props(), seed)
    e.capture_enabled = False
    e.reset(task.props())
    task.attach(e)
    path = opt.out / str(seed)
    job = Report(path)
    job.keep_frames = opt.frames
    adapter = Twin(e, task, opt)
    pilot = Pilot(threaded=False)
    pilot.planner.arm.guard.stand_margin = 0.003
    # Opt-in diagnostic for testing the complete two-exposure behaviour.
    import os

    edge_first = os.getenv("TEST_EDGE_FIRST") == "1"
    if edge_first or os.getenv("TEST_PEDESTAL_FIRST") == "1":
        from relay import pedestal

        normal = pilot.planner.choose

        def prefer(world, q, w, **kwargs):
            if (
                not world.moves
                and not pilot.planner.round
                and world.goal
                and world.goal.mode == "tree"
            ):
                start = time.monotonic()
                if edge_first:
                    from slide import bring_to_edge

                    proposal = bring_to_edge(pilot.planner, world, q, w, start + 12.0)
                else:
                    proposal = pedestal(
                        pilot.planner, world, q, w, start + 32.0, preview_seconds=2.0
                    )
                if proposal:
                    return proposal
                kwargs["budget"] = max(0.01, kwargs["budget"] - (time.monotonic() - start))
            return normal(world, q, w, **kwargs)

        pilot.planner.choose = prefer
    actor = Actor(pilot.planner.arm, job.log, opt.speed / 100, devices=adapter.api)
    try:
        session(
            opt,
            job,
            pilot,
            actor,
            adapter,
            clock=adapter.clock,
            exposure=adapter.exposure,
            pause=adapter.pause,
        )
        result = task.finish(e)
        result.update(
            density_kg_m3=density,
            mass_g={s["name"]: s["mass"] * 1000 for s in task.props() if "density" in s},
            estimated=len(pilot.world.bases),
            moves=pilot.world.moves,
            views=adapter.number,
            engine=opt.engine,
            raster=opt.raster,
            noise=dict(
                rotate_drop=opt.rotate_drop, light=opt.light, px=opt.px, missing=adapter.missing
            ),
            follow=opt.follow,
            servo_samples=adapter.servo_samples,
            max_tracking_error=adapter.max_err,
            drop_signals=adapter.dropped,
            decision=adapter.decision_cost,
            contacts=e.contact_events,
            seconds=result["stop_tick"] * DT,
            wall=time.monotonic() - job.t0,
            fixture=opt.fixture,
        )
        if opt.fixture:
            result.pop("estimated", None)
        (path / "result.json").write_text(encode(result))
        print(
            "TEST",
            seed,
            task.mode,
            result["score"],
            pilot.world.moves,
            result["seconds"],
            round(result["wall"], 2),
            flush=True,
        )
    finally:
        pilot.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("seeds", type=int, nargs="+")
    p.add_argument("--engine", choices=["mujoco", "isaac"], default="mujoco")
    p.add_argument("--raster", action="store_true", help="MuJoCo GL and unprinted materials")
    p.add_argument("--moves", type=int, default=0)
    p.add_argument("--speed", type=float, default=22.0)
    p.add_argument(
        "--follow",
        action="store_true",
        help="Continue finger drive towards PRE on intermittent loss of contact",
    )
    p.add_argument("--seconds", type=float, default=420.0)
    p.add_argument(
        "--density",
        type=float,
        help="Set all package densities in kg/m³ for a matched mass study (defaults to the task distribution)",
    )
    p.add_argument("--fixture", action="store_true", help="one grasp on the packaged input only")
    p.add_argument("--frames", action="store_true")
    p.add_argument(
        "--measure", action="store_true", help="Log poses separately for offline evaluation"
    )
    p.add_argument("--missing", choices=["wrist", "shoulder_down", "left", "right"])
    p.add_argument("--rotate-drop", action="store_true")
    p.add_argument("--light", action="store_true")
    p.add_argument("--px", type=float, default=0.0)
    opt = p.parse_args()
    if opt.fixture:
        if not set(opt.seeds) <= {31026, 31059}:
            p.error("Fixture seeds are 31026 and 31059")
        opt.moves = 1
    if opt.fixture:
        socket.create_connection = no_controller
    if opt.raster and (opt.engine != "mujoco" or opt.fixture):
        p.error("--raster expects the MuJoCo engine and fresh frames")
    quality = "off" if opt.fixture else "fast" if opt.raster else "rtx-speed"
    with Env(engine=opt.engine, quality=quality) as env:
        for seed in opt.seeds:
            run(env, opt, seed)
