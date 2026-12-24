"""One fixed, bounded POS/FLT query on an idle UR. Requires explicit opt-in."""

import fcntl
from pathlib import Path
import socket
import struct
import time
from .readout import STAND

PROGRAM = b"""def sorbonne_feedback():
  if socket_open("127.0.0.1",63352,"sf"):
    local i = 0
    local p = 0
    local f = 0
    while i < 85:
      p = socket_get_var("POS","sf")
      f = socket_get_var("FLT","sf")
      textmsg("SORB_POS=",p)
      textmsg("SORB_FLT=",f)
      if p < 0 or p > 255 or f != 0:
        i = 85
      else:
        i = i + 1
        sleep(0.08)
      end
    end
    socket_close("sf")
  else:
    textmsg("SORB_OPEN_FAILED")
  end
  textmsg("SORB_FINISHED")
end
"""


def idle(samples):
    rows = list(samples)[-100:]
    if (
        len(rows) < 100
        or time.monotonic() - rows[-1]["received_s"] > 0.04
        or rows[-1]["controller_s"] - rows[0]["controller_s"] > 0.21
        or any(not r["normal"] or r["running"] or max(abs(r["v"])) > 1e-4 for r in rows)
    ):
        raise RuntimeError("Need recent stationary, idle, normal UR telemetry")


def preflight():
    for query, answer in (
        (b"is in remote control\n", b"true"),
        (b"robotmode\n", b"robotmode: running"),
        (b"safetystatus\n", b"safetystatus: normal"),
        (b"running\n", b"program running: false"),
    ):
        with (
            socket.create_connection((STAND, 29999), 1) as sock,
            sock.makefile("rb") as stream,
        ):
            stream.readline(256)
            sock.sendall(query)
            result = stream.readline(256).strip().lower()
            if result != answer:
                raise RuntimeError((query, result))


def message(stream):
    n, k = struct.unpack(">IB", stream.read(5))
    if not 5 <= n <= 1000000:
        raise ValueError("Invalid primary frame")
    data = stream.read(n - 5)
    if len(data) != n - 5:
        raise EOFError("Primary feed closed")
    if k == 20:
        return data[10:].decode(errors="replace").strip("\0\n ")
    return ""


def collect(samples, record):
    with (Path.home() / "basketball/.policy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle(samples)
        preflight()
        with (
            socket.create_connection((STAND, 30011), 1) as rx,
            rx.makefile("rb") as stream,
            socket.create_connection((STAND, 30002), 1) as tx,
        ):
            idle(samples)
            tx.sendall(PROGRAM)
            deadline = time.monotonic() + 12
            pos = None
            while time.monotonic() < deadline:
                msg = message(stream)
                if msg.startswith("SORB_POS="):
                    pos = int(msg.split("=")[1])
                elif msg.startswith("SORB_FLT=") and pos is not None:
                    record({"POS": pos, "FLT": int(msg.split("=")[1])})
                    pos = None
                elif msg == "SORB_OPEN_FAILED":
                    raise RuntimeError("Local Robotiq socket could not open")
                elif msg == "SORB_FINISHED":
                    time.sleep(0.3)
                    idle(samples)
                    return
            raise TimeoutError("No completion marker from POS/FLT program")
