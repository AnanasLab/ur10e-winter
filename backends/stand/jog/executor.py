"""RTDE position stream. Only the operator UI can start a station session."""

import math, struct, time, socket
from contextlib import ExitStack
from pathlib import Path
from secrets import randbelow
import numpy as np
from .motion import DT, Planner, feedback, poses, OFFSET, PROFILE

HEADER = struct.Struct(">Hc")
OUT = struct.Struct(">B31diIIiid")
IN = struct.Struct(">Bii6d")
FIELDS = b"timestamp,actual_q,actual_qd,actual_TCP_pose,tcp_offset,actual_TCP_speed,robot_mode,robot_status_bits,safety_status_bits,output_int_register_24,output_int_register_25,output_double_register_24"
INPUT = b"input_int_register_24,input_int_register_25," + b",".join(
    f"input_double_register_{n}".encode() for n in range(24, 30)
)
LOOKAHEAD_S = .035
PROGRAM = (Path(__file__).with_name("position.script").read_text()
           .replace("@LOOKAHEAD@", str(LOOKAHEAD_S))
           .replace("@TCP_SPEED@", str(PROFILE.tcp_speed))
           .replace("@JOINT_STEP@", str(PROFILE.joint_step + 1e-10))
           .replace("@BRAKE@", str(PROFILE.joint_brake))).encode()
JAW_INPUT = b"".join(b",input_int_register_%d" % i for i in range(26,29))
JAW_OUTPUT = b"".join(b",output_int_register_%d" % i for i in range(26,31))
BOTH_IN = struct.Struct(IN.format + "iii")
BOTH_OUT = struct.Struct(OUT.format + "iiiii")
now = time.monotonic


# The existing trip register holds TCP speed for state 5, a jaw reason for 6.
JAW_ERRORS = {
    1: "нет соединения с захватом",
    2: "нет корректного ответа FLT",
    3: "захват не активен или не готов (ACT/STA)",
    4: "некорректный ответ POS/OBJ/GTO/COU/PRE",
    5: "таймаут подтверждения позиции",
    6: "нет подтверждения запуска (GTO)",
    7: "потеря подтверждения движения (GTO)",
    8: "контакт при раскрытии (OBJ=1)",
    9: "сменился номер команды",
    10: "изменились скорость или усилие (SPE/FOR)",
    11: "недопустимый шаг или исходное состояние",
    12: "не подтверждены настройки SPE/FOR",
    13: "изменилась позиция перед стартом",
}


def jaw_failure(row):
    code = int(row.get("trip", 0))
    reason = JAW_ERRORS.get(code, f"сбой контроллера захвата, код {code}")
    if 1000 < code <= 1255:
        reason = f"ошибка захвата FLT=0x{code-1000:02X}"
    seq, pos, obj, phase, beat = row["jaw"]
    return f"Robotiq · {reason} (команда {seq}, POS={pos}, OBJ={obj}, фаза {phase}, отсчёт {beat})"


class Link:
    def __init__(self, stack, connect, *, read_only=False, jaw=None):
        self.jaw = jaw
        self.decoder = OUT if jaw is None else BOTH_OUT
        self.connect = connect
        self.stack = stack
        self.socket = s = stack.enter_context(connect(30004))
        self.f = stack.enter_context(s.makefile("rb"))
        if self.ask(b"V", b"\0\2") != b"\1":
            raise RuntimeError("Нет RTDE v2")
        self.version = struct.unpack(">4I", self.ask(b"v"))
        if self.version[:3] != (5, 22, 2):
            raise RuntimeError("Другая версия контроллера")
        r = self.ask(b"O", struct.pack(">d", 500.0) + FIELDS + (JAW_OUTPUT if jaw else b""))
        if (
            not r[0]
            or r[1:]
            != b"DOUBLE" + b",VECTOR6D" * 5 + b",INT32,UINT32,UINT32,INT32,INT32,DOUBLE" + (b",INT32"*5 if jaw else b"")
        ):
            raise RuntimeError(r)
        self.out = r[0]
        if not read_only:
            r = self.ask(b"I", INPUT + (JAW_INPUT if jaw else b""))
            if not r[0] or r[1:] != b"INT32,INT32" + b",DOUBLE" * 6 + (b",INT32"*3 if jaw else b""):
                raise RuntimeError("Регистры RTDE заняты")
            self.recipe = r[0]
        if self.ask(b"S") != b"\1":
            raise RuntimeError("Нет потока")
        s.settimeout(0.35)
        self.seq = randbelow(90000000) + 10000
        self.baseline = None

    def send(self, kind, payload, *, deadline=None):
        packet = HEADER.pack(3 + len(payload), kind) + payload
        if deadline is not None and now() >= deadline:
            return False
        self.socket.sendall(packet)
        return True

    def get(self):
        while True:
            n, k = HEADER.unpack(self.f.read(3))
            if n < 3:
                raise ValueError("RTDE header")
            data = self.f.read(n - 3)
            if k != b"M":
                return k, data
            if b"SafetySetup has not been confirmed" not in data:
                raise RuntimeError(data)

    def ask(self, k, body=b""):
        self.send(k, body)
        a, d = self.get()
        if a != k:
            raise RuntimeError(a)
        return d

    def sample(self):
        k, b = self.get()
        if k != b"U" or b[0] != self.out:
            raise RuntimeError("RTDE packet")
        a = self.decoder.unpack(b)
        tick = a[1]
        delay = now() - tick
        if self.baseline is None or delay < self.baseline:
            self.baseline = delay
        # URSim has a virtual clock that runs slower than wall time.
        # Check interarrival gaps there. On hardware also track buffered age.
        received = now()
        gap = received - getattr(self, "received", received)
        self.received = received
        if gap > 0.022 or (
            self.socket.family != socket.AF_UNIX and delay - self.baseline > 0.022
        ):
            raise TimeoutError(
                f"Запоздала телеметрия (интервал {gap*1000:.2f} мс, "
                f"отставание {(delay-self.baseline)*1000:.2f} мс, предел 22 мс)"
            )
        if not all(map(math.isfinite, a)) or a[32] != 7 or not a[33] & 1 or a[34] != 1:
            raise RuntimeError(f"Режим UR {a[32]}, статус {a[34]}")
        return dict(
            t=tick,
            q=np.array(a[2:8]),
            v=np.array(a[8:14]),
            tcp=np.array(a[14:20]),
            offset=np.array(a[20:26]),
            speed=math.hypot(*a[26:29]),
            running=bool(a[33] & 2),
            ack=a[35],
            state=a[36],
            trip=a[37], jaw=a[38:],
        )

    def publish(self, q=None, exit=False, *, deadline=None):
        if q is None:
            if not exit:
                raise ValueError("Нет цели")
            q = self.last_goal
        if not np.isfinite(q).all() or max(abs(q)) > 2 * np.pi:
            raise ValueError("Угол сустава")
        if hasattr(self, "last_goal") and np.max(abs(q - self.last_goal)) > PROFILE.joint_step + 1e-10:
            raise ValueError("Разрыв траектории")
        args = (self.recipe, self.seq, int(exit), *q)
        payload = IN.pack(*args) if self.jaw is None else BOTH_IN.pack(*args, *self.jaw.request)
        if not self.send(b"U", payload, deadline=deadline):
            return False
        self.last_goal = q.copy()
        return True

    def begin(self, pos):
        last = None
        for _ in range(50):
            r = self.sample()
            if r["running"] or max(abs(r["v"])) > 0.001:
                raise RuntimeError("Робот занят")
            if last is not None and r["t"] - last > 0.01:
                raise TimeoutError("Пропуск RTDE")
            last = r["t"]
        check_tcp(r, feedback(r["q"], pos), self.socket)
        self.publish(r["q"])
        tx = self.stack.enter_context(self.connect(30002))
        for _ in range(6):
            r = self.sample()
            if r["running"] or max(abs(r["v"])) > 0.001:
                raise RuntimeError("Робот занят")
        tx.sendall(PROGRAM if self.jaw is None else self.jaw.program)
        until = now() + 3
        while now() < until:
            r = self.sample()
            if r["running"] and r["state"] == 1 and r["ack"] == self.seq:
                return r
        raise TimeoutError("UR не подтвердил запуск")


def check_tcp(row, x, sock):
    # Only the isolated simulation uses nominal UR kinematics over a Unix socket.
    tolerance = 0.015 if sock.family == socket.AF_UNIX else 0.002
    if (
        max(abs(row["offset"] - OFFSET)) > 0.0001
        or np.linalg.norm(row["tcp"][:3] - poses(x)["tcp"][:3, 3]) > tolerance
    ):
        raise RuntimeError("TCP не совпадает с калибровкой")


def session(connect, pos, control, report, *, planner=None, observe=None, jaw=None):
    """control(row, age) returns held keys or None for a latched stop."""
    with ExitStack() as stack:
        p = planner or Planner()
        if planner is None:
            stack.callback(p.close)
        link = Link(stack, connect, jaw=jaw)
        r = link.begin(pos)
        p.reset(feedback(r["q"], pos))
        t0 = due = last = r["t"]
        lastsent = t0
        closing = False
        failure = ""
        try:
            while True:
                deadline = now() + DT
                t = r["t"]
                if observe:
                    observe(r)
                code = r["state"]
                if code == 6:
                    failure = jaw_failure(r)
                elif code == 5 or r["speed"] > PROFILE.tcp_speed:
                    failure = "Лимит скорости TCP"
                elif not failure:
                    if code == 3:
                        failure = "Таймаут команд UR"
                    elif code == 4:
                        failure = "Разрыв потока команд"
                    elif t - last > 0.012 or t < last:
                        failure = "Пропуск RTDE"
                    elif max(abs(r["v"])) > PROFILE.joint_speed:
                        failure = "Скорость сустава"
                    elif max(abs(r["offset"] - OFFSET)) > 0.0001:
                        failure = "Изменился TCP"
                if not r["running"]:
                    if not closing:
                        closing = True
                        failure = failure or "Программа завершена извне"
                        until = t + 1.0
                    # The program bit clears before encoder noise settles.
                    # Require 50 ms of observed rest before releasing ownership.
                    stable = 0
                    while stable < 25 and r["t"] < until:
                        r = link.sample()
                        if observe:
                            observe(r)
                        if r["running"]:
                            raise RuntimeError("Контроллер занят")
                        if max(abs(r["v"])) <= 0.001 and r["speed"] < 0.001:
                            stable += 1
                        else:
                            stable = 0
                    if stable < 25:
                        raise RuntimeError("Нет подтверждения остановки")
                    if failure:
                        raise RuntimeError(failure)
                    if code != 2:
                        raise RuntimeError("Внештатная остановка")
                    return r
                x = feedback(r["q"], pos)
                last = t
                if not closing and (failure or t >= due - 1.0e-6):
                    keys = control(r, t - t0)
                    if failure or keys is None:
                        link.publish(exit=True)
                        closing = True
                        until = t + 1
                    elif r["ack"] == link.seq:
                        check_tcp(r, x, link.socket)
                        link.seq += 1
                        goal = p.drive(
                            x, r["v"], keys, deadline=deadline, publish=link.publish
                        )
                        lastsent = t
                        due = t + DT
                        report(r, x, goal, p.why)
                    elif t - lastsent > 0.24:
                        raise TimeoutError("Нет подтверждения UR")
                if closing and t > until:
                    raise TimeoutError("Нет подтверждения остановки")
                r = link.sample()
        finally:
            if not closing:
                try:
                    link.publish(exit=True)
                except OSError:
                    pass
