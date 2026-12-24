"""UR10e and 2F-140 adapter. No sockets on import or during self-check.

Use the stand's measured chess driver for servo timing, RTDE and load monitoring.
The only actuator entry is a foreground operator session in station.py.
"""

import sys, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from arm import Way
from stand.sensors import DEFAULT_LIVE
from stand.fingers import Fingers
from stand.schedule import check_edge, compile_move, statistics, edge, open_transit
from recovery import retreat
from collision import swept_tree, neighbours


def dependencies():
    base = Path.home() / "basketball"
    live = DEFAULT_LIVE
    for d in (live, base, base / "deps"):
        if str(d) not in sys.path:
            sys.path.append(str(d))
    import driver, grip, flow

    home = json.loads((live / "home.json").read_text())
    table = json.loads((live / "pre.json").read_text())["table"]
    gaps = np.array([item["gap_mm"] * 0.001 for item in table])
    return SimpleNamespace(driver=driver, grip=Fingers(grip), flow=flow, gaps=gaps, home=home)


class NeedsView(Exception):
    """The stand pose changed. Re-observe before issuing a movement."""


class GripperFault(RuntimeError):
    pass


def idle_jaw(g):
    if (g.get("ACT"), g.get("STA"), g.get("FLT")) != (1, 3, 0):
        raise GripperFault("Захват не готов. Проверьте активацию и код FLT на пульте.")
    return g["OBJ"] == 3 or (
        g["GTO"] == 0 and g["OBJ"] in (0, 3) and g["COU"] == 0 and abs(g["PRE"] - g["POS"]) <= 5
    )


class Actor:
    def __init__(self, arm, log, tcps=0.22, devices=None, watch=None):
        self.api = devices or dependencies()
        self.arm = arm
        self.log = log
        self.watch = watch or (lambda: None)
        self.robot = self.api.driver.Driver(self.api.home, self.watch, self.report)
        self.tcps = tcps
        self.gaps = self.api.gaps
        self.samples = 0

    def report(self, event, **kw):
        if event == "telemetry":
            self.samples += 1
            if self.samples % 5:
                return
        self.log(event, **kw)

    def width(self, pos):
        return float(self.gaps[int(pos)])

    def register(self, w):
        return int(np.argmin(np.abs(self.gaps[:227] - w)))

    def position(self):
        r = self.api.driver.state()
        self.api.driver.verify(r, None, self.robot.offset)
        return r["q"].copy()

    def read(self, q):
        g = self.api.grip.sample_state(self.robot, q)
        self.log("fingers", **g)
        if not 0 <= g.get("POS", -1) <= 255:
            raise GripperFault("Нет ответа POS")
        return g

    def start(self, activate=False):
        self.api.driver.ready()
        q = self.position()
        g = self.read(q)
        if (g["ACT"], g["STA"], g["FLT"], g["GTO"], g["COU"]) == (0, 0, 0, 0, 0):
            if not activate:
                raise GripperFault(
                    "Захват не активирован. С пустыми пальцами и свободным ходом "
                    "используйте play --activate или активируйте захват на пульте."
                )
            # An explicit operator action on a cold, fault-free gripper only.
            # Reuse the commissioned stationary sequence from the stand.
            self.log("activate")
            self.api.grip.interface.activate(self.robot, q)
            g = self.read(q)
        if not idle_jaw(g):
            raise GripperFault("Перед стартом пальцы должны быть свободны")
        return q, g

    def fingers(self, g, q, target, release=False, closing=False):
        if not idle_jaw(g) and not (release and g["OBJ"] == 2):
            raise GripperFault("Неожиданный контакт до изменения раскрытия")
        resume = g["GTO"] == 0
        # Reuse the tested stationary gripper transaction. Bound each increment.
        while True:
            self.watch()
            prev = g["POS"]
            n = int(np.clip(target, prev - 45, prev + 45))
            if n == prev and not release and not closing:
                return g
            g = self.api.grip.run_station(
                self.robot, q, n, prev, release=release, resume_open=resume
            )
            self.log("fingers", target=n, **g)
            if g["FLT"] or g["PRE"] != n or g["SPE"] != self.api.grip.SPEED or g["FOR"] != 0:
                raise GripperFault(f"Проверьте состояние захвата. FLT={g['FLT']}, PRE={g['PRE']}")
            if closing and g["OBJ"] == 2:
                return g
            if g["OBJ"] != 3 or abs(n - g["POS"]) > 5:
                raise GripperFault("Раскрытию пальцев мешает препятствие")
            if n == target:
                return g
            resume = release = False

    def opening(self, q, old, new, phase, goal, others):
        steps = [Way(phase, q, new, new)]
        if not self.arm.clear(q, old, q, new):
            return self.arm.reason
        return swept_tree(q, old, steps, goal) or neighbours(q, old, steps, others)

    def release_gap(self, start, steps, width, opened, goal, others):
        """Adapt the exit gap if the fingers contacted wider faces than expected.

        A concave shape can wedge against the already open pads during
        approach. Reissuing the same actuator position would not release it.
        Check the wider sweep and the entire exit before committing to it.
        """
        target = min(0.14, self.width(opened))
        if target - width >= 0.008:
            return opened
        # Little or no travel on closing suggests that an extremity
        # of a non-convex lid was already between the open fingers.
        # Give it extra room to clear the pads if the corridor permits.
        wider = (0.032, 0.024) if target - width < 0.003 else ()
        for extra in (*wider, 0.016, 0.012, 0.008, 0.005):
            index = self.register(min(0.14, width + extra))
            gap = min(0.14, self.width(index))
            if gap <= target or gap - width < 0.004:
                continue
            if self.opening(start, width, gap, "release", goal, others):
                continue
            if not check_edge(self.arm, goal, start, gap, steps, others):
                self.log("exit_gap", planned=target, contact=width, adjusted=gap)
                return index
        return opened

    def undo_grip(self, q, steps, width, opened, goal, others):
        """Free the package on its original support when a lift is inadvisable."""
        source = self.release_gap(q, steps, width, opened, goal, others)
        if self.width(source) - width >= 0.003:
            return source
        # A near full-span contact can leave less travel than we require
        # for placing. It still makes sense to undo the squeeze on the table.
        # Verify the maximum opening and reverse path, then require OBJ=3
        # from the fingers before lifting the hand.
        full = self.register(0.14)
        gap = min(self.width(full), 0.14)
        if (
            gap > width
            and not self.opening(q, width, gap, "release", goal, others)
            and not check_edge(self.arm, goal, q, gap, steps, others)
        ):
            self.log("exit_gap", planned=self.width(opened), contact=width, adjusted=gap)
            return full
        raise GripperFault("Для разжатия пальцев у исходной опоры не хватает места")

    def prepare(self, p, q, g, goal, others=()):
        """Plan every transition, including closing into free space on a miss."""
        opened = self.register(p.grip.open)
        w = min(self.width(opened), 0.14)

        def opening(q, old, new, phase):
            return self.opening(q, old, new, phase, goal, others)

        why = opening(q, min(self.width(g["POS"]), 0.14), w, "open")
        if why:
            return None, "open:" + why
        if getattr(p, "method", None) == "slide":
            why = check_edge(self.arm, goal, q, w, p.steps, others)
            if why:
                return None, "slide:" + why
            return ([edge(q, p.steps, "slide", self.tcps)], opened, None), ""
        blocks = compile_move(p, q, self.tcps)
        for block, width in zip(blocks, (w, p.grip.width, w)):
            steps = [n for i, n in block["stops"]]
            why = check_edge(self.arm, goal, block["q"][0], width, steps, others)
            if why:
                alternate = open_transit(self.arm, goal, block, width, others, self.tcps)
                if alternate is None:
                    return None, block["phase"] + ":" + why
                block.update(alternate)
                self.log("open_transit", phase=block["phase"], obstacle=why)
        pick = blocks[0]["q"][-1]
        drop = blocks[1]["q"][-1]
        why = opening(drop, p.grip.width, w, "release")
        if why:
            return None, "release:" + why
        first = self.register(max(0.003, p.grip.width - 0.018))
        last = self.register(max(0.005, p.grip.width - 0.004))
        for closed in range(first, last - 1, -1):
            gap = self.width(closed)
            why = opening(pick, w, gap, "close")
            if not why:
                break
        else:
            return None, "close:" + why
        return (blocks, opened, closed), ""

    def perform(self, b, holding=None):
        self.watch()
        self.log("motion", **statistics(b))
        self.robot.move(b, holding=holding)
        return self.position()

    def go_back(self, q, g, steps, goal, others=()):
        w = min(self.width(g["POS"]), 0.14)
        why = check_edge(self.arm, goal, q, w, steps, others)
        if why:
            raise RuntimeError("Для возврата требуется свободный проход. " + why)
        return self.perform(edge(q, steps, "recover", self.tcps))

    def stable(self, contact, g):
        return (
            (g["ACT"], g["STA"], g["FLT"], g["GTO"], g["OBJ"]) == (1, 3, 0, 1, 2)
            and g["PRE"] == contact["PRE"]
            and g["SPE"] == self.api.grip.SPEED
            and g["FOR"] == 0
            and abs(self.width(g["POS"]) - self.width(contact["POS"])) <= 0.003
        )

    def retained(self, contact, measured, width):
        """The pads may first catch an edge and then settle on the intended faces.

        Only recognise the second configuration when it closes inwards, lands
        on the planned width and remains clearly above free closure. The caller
        verifies two stationary samples against each other and rechecks the path.
        """
        if self.stable(contact, measured):
            return True
        first = self.width(contact["POS"])
        actual = self.width(measured["POS"])
        if not (width < first and actual < first and first - actual <= 0.008):
            return False
        if actual < self.width(contact["PRE"]) + 0.005:
            return False
        reference = dict(contact, POS=self.register(width))
        return self.stable(reference, measured)

    def continuation(self, q, original, index, width, goal, others):
        """Retiming from rest on the same checked branch after a transient contact signal."""
        start = original["q"][index]
        if np.max(np.abs(start - q)) > 0.0035:
            return
        steps = [s for i, s in original["stops"] if i > index]
        if not steps:
            steps = [original["stops"][-1][1]]
        if not check_edge(self.arm, goal, q, min(0.14, width), steps, others):
            return edge(q, steps, "deliver", self.tcps)

    def at_lift_off(self, q, deliver, index):
        """Within a few mm of the same support, before any horizontal transit."""
        from arm import center

        if index > deliver["stops"][0][0] or deliver["stops"][0][1].phase != "lift":
            return False
        if np.max(np.abs(q - deliver["q"][index])) > 0.0035:
            return False
        delta = center(q, 0.08) - center(deliver["q"][0], 0.08)
        return np.linalg.norm(delta[:2]) < 0.002 and -0.001 <= delta[2] <= 0.006

    def release_here(self, fetch, q, g, opened, goal, others):
        steps = [s for i, s in fetch["stops"]][:-1][::-1] + [
            Way("observe", fetch["q"][0], 0.0, 0.0)
        ]
        width = self.width(g["POS"])
        source = self.undo_grip(q, steps, width, opened, goal, others)
        gap = min(self.width(source), 0.14)
        if self.opening(q, width, gap, "release", goal, others):
            raise GripperFault("Препятствие у пальцев при возврате")
        g = self.fingers(g, q, source, release=True)
        q = self.go_back(q, g, steps, goal, others)
        return False, q, g

    def execute(self, p, q, g, goal, prepared, others=(), *, verify_open=False):
        blocks, opened, closed = prepared
        if getattr(p, "method", None) == "slide":
            g = self.fingers(g, q, opened)
            width = min(0.14, self.width(g["POS"]))
            if check_edge(self.arm, goal, q, width, p.steps, others):
                return False, q, g
            return True, self.perform(blocks[0]), g
        fetch, deliver, withdraw = blocks
        if np.max(abs(q - self.position())) > 0.0018:
            raise NeedsView()
        g = self.fingers(g, q, opened)
        if verify_open:
            # Verify actual rather than commanded jaw separation before descent.
            width = min(self.width(g["POS"]), 0.14)
            steps = [step for _, step in fetch["stops"]]
            why = check_edge(
                self.arm, goal, q, width, steps, [*others, p.obj] if p.obj.kind == "box" else others
            )
            if why:
                raise GripperFault("Спуск отменён при измеренном раскрытии " + why)
        q = self.perform(fetch)
        g = self.fingers(g, q, closed, closing=True)
        width = self.width(g["POS"])
        if g["OBJ"] != 2:
            # A miss is a completed attempt. Open at the source and remeasure.
            self.log("empty", width=width)
            g = self.fingers(g, q, opened)
            steps = [s for i, s in fetch["stops"]][:-1][::-1] + [
                Way("observe", fetch["q"][0], 0.0, 0.0)
            ]
            q = self.go_back(q, g, steps, goal, others)
            return False, q, g
        actual = [s for i, s in deliver["stops"]]
        why = check_edge(self.arm, goal, q, min(0.14, width), actual, others)
        destination = deliver["q"][-1]
        release = self.release_gap(
            destination, [s for _, s in withdraw["stops"]], width, opened, goal, others
        )
        if min(0.14, self.width(release)) - width < 0.004:
            why = why or "release_space"
        if why:
            # The contact geometry changed enough to invalidate the intended route.
            self.log("changed", width=width, reason=why)
            return self.release_here(fetch, q, g, opened, goal, others)
        valid = np.flatnonzero(
            (self.gaps >= max(0.008, width - 0.019)) & (self.gaps <= width + 0.012)
        )
        window = (int(valid.min()), int(valid.max()))
        remaining = deliver
        contact = g.copy()
        while True:
            try:
                q = self.perform(remaining, window)
                break
            except ValueError as exc:
                if "_FAIL_LOAD" not in str(exc):
                    raise
                # The driver has stopped its programme. Read the stationary
                # controller and registers anew, never reset a fault or close again.
                self.api.driver.ready()
                q = self.position()
                g = self.read(q)
                i = int(np.argmin(np.linalg.norm(deliver["q"] - q, axis=1)))
                if not idle_jaw(g):
                    second = self.read(q)
                    if not idle_jaw(second):
                        if not self.stable(g, second) or abs(second["POS"] - g["POS"]) > 2:
                            raise
                        retained = self.retained(contact, g, p.grip.width) and self.retained(
                            contact, second, p.grip.width
                        )
                        if not retained or remaining is not deliver:
                            # The pads shifted on the first millimetres of lift.
                            # Undo this grip over its support if both stationary
                            # readings agree, without transporting a slipping load.
                            if (
                                self.at_lift_off(q, deliver, i)
                                and self.stable(g, g)
                                and contact["PRE"] == second["PRE"]
                                and contact["POS"] < second["POS"] < second["PRE"]
                            ):
                                self.log("early_slip", initial=contact["POS"], actual=second["POS"])
                                return self.release_here(fetch, q, second, opened, goal, others)
                            raise
                        remaining = self.continuation(
                            q, deliver, i, self.width(second["POS"]), goal, others
                        )
                        if remaining is None:
                            raise
                        self.log(
                            "restored",
                            index=i,
                            samples=len(deliver["q"]),
                            pos=second["POS"],
                            original=contact["POS"],
                            planned=p.grip.width,
                        )
                        continue
                    g = second
                # A confirmed lost item. Return via the already travelled
                # portion of the measured path, then rescan.
                past = [s for _, s in fetch["stops"]] + [
                    next(n for n in p.steps if n.phase == "grip")
                ]
                past.extend(s for j, s in deliver["stops"] if j <= i)
                route = retreat(p, past, dict(q=q), False, start_q=fetch["q"][0])
                if self.opening(
                    q, min(0.14, self.width(g["POS"])), self.width(opened), "recover", goal, others
                ):
                    raise
                g = self.fingers(g, q, opened)
                q = self.go_back(q, g, route, goal, others)
                return False, q, g
        g = self.read(q)
        success = g["OBJ"] == 2
        g = self.fingers(g, q, release, release=success)
        q = self.perform(withdraw)
        return success, q, g
