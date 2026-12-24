"""Physical stand preflight, fixed read-only jaw program and observation."""

from contextlib import contextmanager
from pathlib import Path
import socket, time, fcntl, json
import numpy as np
from sorbonne_control.readout import STAND, rtde
from sorbonne_control.jaw_feedback import preflight, idle, message
from .motion import Planner, feedback, poses, OFFSET

READ = b"""def read_opening():
  if socket_open("127.0.0.1",63352,"width"):
    textmsg("JOG_POS=",socket_get_var("POS","width"))
    textmsg("JOG_FLT=",socket_get_var("FLT","width"))
    socket_close("width")
  end
  textmsg("JOG_DONE")
end
"""


@contextmanager
def exclusive():
    with (Path.home() / "basketball/.policy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def connect(port):
    if port not in (30011, 30002, 30004):
        raise ValueError(port)
    s = socket.create_connection((STAND, port), 1.0)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return s


def still():
    with rtde() as f:
        rows = [f.read() for _ in range(105)]
    idle(rows)
    r = rows[-1]
    if r["safety_bits"] != 1 or max(abs(r["offset"] - OFFSET)) > 0.0001:
        raise RuntimeError("Проверьте TCP или режим UR")
    return r


def opening():
    preflight()
    r = still()
    with connect(30011) as rx, rx.makefile("rb") as stream, connect(30002) as tx:
        tx.sendall(READ)
        until = time.monotonic() + 4
        pos = fault = None
        while time.monotonic() < until:
            msg = message(stream)
            if msg.startswith("JOG_POS="):
                pos = int(msg.split("=")[1])
            if msg.startswith("JOG_FLT="):
                fault = int(msg.split("=")[1])
            if msg == "JOG_DONE":
                break
        else:
            raise TimeoutError("Нет ответа захвата")
    time.sleep(0.2)
    r = still()
    if fault != 0 or pos is None or not 0 <= pos <= 255:
        raise RuntimeError(f"Захват POS {pos}, FLT {fault}")
    x = feedback(r["q"], pos)
    if np.linalg.norm(poses(x)["tcp"][:3, 3] - r["tcp"][:3]) > 0.002:
        raise RuntimeError("Проверьте смещение TCP")
    return pos, r


def reading(p, pos, r):
    x = feedback(r["q"], pos)
    out = p.measure(x)
    out.update(
        pos=pos,
        t=r["controller_s"],
        error_mm=1000 * np.linalg.norm(poses(x)["tcp"][:3, 3] - r["tcp"][:3]),
        limit=p.g.path(x, x),
    )
    return out


if __name__ == "__main__":
    with exclusive():
        p = Planner()
        pos, row = opening()
        print(json.dumps(reading(p, pos, row), ensure_ascii=False))
        p.close()
