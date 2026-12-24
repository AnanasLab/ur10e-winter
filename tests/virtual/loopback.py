"""Client for an isolated URSim. No IP, port or URScript is accepted from callers."""

from contextlib import ExitStack
import json
import math
from pathlib import Path
import select
import socket
import struct
import sys
import time

HEADER = struct.Struct(">Hc")
OUTPUT = struct.Struct(">Bd6d6diIIii3d")
INPUT = struct.Struct(">Bii7d")
OUT_FIELDS = "timestamp,actual_q,actual_qd,robot_mode,robot_status_bits,safety_status_bits,output_int_register_24,output_int_register_25,output_double_register_24,speed_scaling,target_speed_fraction"
INPUT_FIELDS = "input_int_register_24,input_int_register_25," + ",".join(
    f"input_double_register_{i}" for i in range(24, 31)
)


def connect(port):
    if {name for _, name in socket.if_nameindex()} != {"lo"} or not Path(
        "/.dockerenv"
    ).exists():
        raise RuntimeError("URSim requires an isolated Docker network namespace")
    sock = socket.create_connection(("127.0.0.1", port), 2)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


def dashboard(query):
    if query not in (
        "robotmode",
        "power on",
        "brake release",
        "get robot model",
        "running",
    ):
        raise ValueError(query)
    with connect(29999) as s, s.makefile("rb") as f:
        f.readline()
        s.sendall((query + "\n").encode())
        return f.readline().decode().strip()


def startup():
    deadline = time.monotonic() + 125
    previous = ""
    while time.monotonic() < deadline:
        try:
            mode = dashboard("robotmode").split(":")[-1].strip()
            if mode != previous:
                print(mode, file=sys.stderr, flush=True)
                previous = mode
                if mode == "POWER_OFF":
                    dashboard("power on")
                if mode == "IDLE":
                    dashboard("brake release")
            if mode == "RUNNING":
                return dashboard("get robot model")
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError("URSim did not start")


