"""Organizer-only adapter. Importing it never opens a device."""
import json
import sys
import time
from pathlib import Path
import numpy as np
from sorbonne_control.readout import STAND
from sorbonne_control.control import HOME
from sorbonne_control.jaw_feedback import preflight
from .jog import stand
from .jog.motion import OFFSET, feedback
from .fingers import Fingers
from .servo import require


def drivers():
    live = Path.home() / "chess-play/current/live"
    base = Path.home() / "basketball"
    for path in (live, base, base / "deps"):
        sys.path.append(str(path))
    import driver, grip
    home = json.loads((live / "home.json").read_text())
    require(driver.HOST == STAND and np.array_equal(OFFSET, home["offset"]), "Stand or TCP mismatch")
    return driver, Fingers(grip), home


def validate_jaw(g):
    fields = ("POS", "PRE", "OBJ", "FLT", "ACT", "STA", "GTO", "COU", "FOR", "SPE")
    require(all(type(g.get(k)) is int and 0 <= g[k] <= 255 for k in fields), "Incomplete jaw read")
    require((g["ACT"], g["STA"], g["FLT"]) == (1, 3, 0),
            f"Robotiq не готов (ACT={g['ACT']}, STA={g['STA']}, FLT=0x{g['FLT']:02X})")


def check_jaw(g, held):
    validate_jaw(g)
    if held:
        require(g["OBJ"] == 2 and g["GTO"] == 1, "Lost contact")
    else:
        if g["GTO"] == g["COU"] == g["OBJ"] == 0:
            require(abs(g["POS"] - g["PRE"]) <= 5,
                    f"Robotiq остановлен до цели (POS={g['POS']}, PRE={g['PRE']}, GTO=0). "
                    "Проверьте положение пальцев и отсутствие препятствий.")
        else:
            require(g["OBJ"] == 3, f"Robotiq не готов (POS={g['POS']}, PRE={g['PRE']}, "
                    f"GTO={g['GTO']}, OBJ={g['OBJ']}, COU={g['COU']})")


class Hardware:
    connect = staticmethod(stand.connect)
    pos = None
    contact = False

    def __init__(self, observer, cameras):
        self.observer = observer
        self.cameras = cameras
        self.driver, self.grip, home = drivers()
        require(self.grip.SPEED == 12, "Robotiq speed profile mismatch")
        self.robot = self.driver.Driver(home, lambda: self.watch(), lambda *a, **kw: None)
        end = time.monotonic() + 10
        required = ["state", *cameras]
        while True:
            rows = observer.latest()
            missing = [k for k in required if k not in rows]
            if not missing:
                break
            if time.monotonic() > end:
                status = observer.feed_status()
                details = []
                for key in missing:
                    feed = status.get(key, {})
                    reason = observer.errors.get(key) or feed.get("error") or "no samples"
                    device = feed.get("device") or ""
                    details.append(f"{key} {device} ({reason})")
                raise TimeoutError("Missing stand data after 10s: " + ", ".join(details))
            time.sleep(.05)
        time.sleep(.35)
        self.check()

    def check(self):
        rows = self.observer.latest()
        require(not self.observer.stopped and not any(
            k in self.observer.errors for k in ["state", *self.cameras]), "Stand feed stopped")
        r = rows["state"]
        require(0 <= r["age"] <= .04 and r["normal"] and r["safety_bits"] == 1
                and max(abs(r["offset"] - OFFSET)) <= .0001, "Invalid telemetry")
        for k in self.cameras:
            require(0 <= rows[k]["age"] <= .35, "Stale frame " + k)
            require(rows[k]["q_image"] is not None, "No synchronized pose for " + k)
        return rows

    def _stationary_sample(self):
        self.watch()
        preflight()
        r = stand.still()
        self.driver.verify(r, None, self.robot.offset)
        self.in_transaction = True
        try:
            g = self.grip.sample_state(self.robot, r["q"])
        finally:
            self.in_transaction = False
        return r["q"], g

    # Organizer-only consent for the first stationary preflight of this attempt.
    # A stopped PRE remains the previous request, never a new finger command.
    resume_idle = False
    interrupted = None

    def _verify_interrupted(self, q, g):
        validate_jaw(g)
        require(not self.contact and max(abs(q - HOME[:6])) < .002,
                "Проверка прерванного захвата возможна только в HOME")
        require(g["GTO"] == g["OBJ"] == g["COU"] == 0
                and 5 < abs(g["POS"] - g["PRE"]) <= 45,
                "Нет подтверждения остановленного захвата после прерывания")
        if self.interrupted is not None:
            require(g == self.interrupted, "Состояние захвата изменилось после проверки")

    def stationary(self):
        q, g = self._stationary_sample()
        if self.resume_idle:
            self.resume_idle = False
            require(self.pos is None, "Допуск действителен только перед стартом")
            self._verify_interrupted(q, g)
            for _ in range(2):
                time.sleep(.12)
                q, next_g = self._stationary_sample()
                self._verify_interrupted(q, next_g)
                require(next_g == g, "Показания захвата нестабильны")
            self.interrupted = g.copy()
        elif self.interrupted is not None:
            # Revalidate once immediately before entering the servo loop.
            self._verify_interrupted(q, g)
            self.interrupted = None
        else:
            check_jaw(g, self.contact)
        if self.pos is not None:
            require(abs(g["POS"] - self.pos) <= 5, "Unexpected jaw change")
        self.g, self.pos = g, g["POS"]
        return q

    def wait_home_rest(self, log, *, after_move):
        """One interruptible pause. Never replace the subsequent RTDE check."""
        log("home_settle", pos=self.pos, seconds=2.5,
            phase="after_arm" if after_move else "after_jaw")
        for _ in range(100):
            self.watch()
            if after_move:
                state = self.observer.latest()["state"]
                require(not state["running"], "Контроллер занят после HOME")
                require(max(abs(state["q"] - HOME[:6])) < .002, "Рука сместилась из HOME")
            time.sleep(.025)
        self.watch()

    def prepare_home(self, q, guard, log, *, arm_moved=False):
        """Open only on a verified empty stationary stand, after arm arrival."""
        require(not self.contact and max(abs(q - HOME[:6])) < .002, "Требуется HOME")
        if self.interrupted is not None:
            q = self.stationary()
        require(not guard.path(feedback(q, self.pos), feedback(q, 0)),
                "Нет свободного пути для раскрытия захвата в HOME")
        # Mechanical fully open is 0, encoder feedback may stop a few counts short.
        for _ in range(7):
            if self.pos <= 3 and abs(self.g["PRE"] - self.pos) <= 5:
                break
            self.watch()
            old = self.pos
            step = max(0, old - 45)
            self.move_jaw(q, step)
            require(not self.contact and (self.pos < old or (step == 0 and self.pos <= 5)),
                    "Захват не раскрылся")
            log("home_open", previous=old, target=step, pos=self.pos)
            if step == 0:
                break
        require(self.pos <= 5 and self.g["PRE"] <= 8, "Раскрытие в HOME не подтверждено")
        if not arm_moved:
            self.wait_home_rest(log, after_move=False)
        self.watch()
        measured = stand.still()["q"]
        require(max(abs(measured - HOME[:6])) < .002, "Рука сместилась из HOME")
        return measured

    def move_jaw(self, q, step):
        self.watch()
        preflight()
        self.driver.verify(stand.still(), q, self.robot.offset)
        require(abs(step - self.pos) <= 45 and (not self.contact or step < self.pos), "Invalid jaw step")
        self.watch()
        self.in_transaction = True
        try:
            g = self.grip.run_station(self.robot, q, step, self.pos,
                                      release=self.contact, resume_open=self.g["GTO"] == 0)
        finally:
            self.in_transaction = False
        held = step > self.pos and g.get("OBJ") == 2
        check_jaw(g, held)
        require(g["PRE"] == step and g["FOR"] == 0 and g["SPE"] == self.grip.SPEED
                and g["GTO"] == 1 and (held or (g["OBJ"] == 3 and abs(step-g["POS"]) <= 5)),
                "Unconfirmed Robotiq command")
        self.g, self.pos, self.contact = g, g["POS"], held
