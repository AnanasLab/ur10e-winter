"""Output-only acquisition. No arm scripts, Dashboard, input recipes or robot writes."""

import socket
import struct
from time import monotonic
from contextlib import contextmanager
import numpy as np

STAND = __import__("os").environ.get("UR10E_HOST", "ur10e.invalid")
HEADER = struct.Struct(">Hc")
NAMES = b"timestamp,actual_q,actual_qd,actual_TCP_pose,tcp_offset,robot_mode,robot_status_bits,safety_status_bits"
TYPES = b"DOUBLE,VECTOR6D,VECTOR6D,VECTOR6D,VECTOR6D,INT32,UINT32,UINT32"
STATE = struct.Struct(">B25diII")


def packet(stream):
    head = stream.read(HEADER.size)
    if len(head) != HEADER.size:
        raise EOFError("RTDE stream interrupted")
    size, code = HEADER.unpack(head)
    if size < HEADER.size:
        raise ValueError("Invalid RTDE frame")
    payload = stream.read(size - HEADER.size)
    if len(payload) != size - HEADER.size:
        raise EOFError("Incomplete RTDE frame")
    if code == b"M":
        raise RuntimeError(f"RTDE message {payload!r}")
    return code, payload


def request(sock, stream, code, payload=b""):
    if code not in (b"V", b"v", b"O", b"S"):
        raise ValueError("Only handshake and output subscription allowed")
    sock.sendall(HEADER.pack(HEADER.size + len(payload), code) + payload)
    got, body = packet(stream)
    if got != code:
        raise ValueError(f"Unexpected RTDE reply {got!r}")
    return body


def decode(body, recipe):
    if len(body) != STATE.size or body[0] != recipe:
        raise ValueError("Unexpected RTDE output")
    a = STATE.unpack(body)
    t = a[1]
    q, dq, tcp, offset = np.array(a[2:26]).reshape(4, 6)
    mode, bits, safety = a[-3:]
    return dict(
        controller_s=t,
        received_s=monotonic(),
        q=q,
        v=dq,
        tcp=tcp,
        offset=offset,
        mode=mode,
        robot_bits=bits,
        safety_bits=safety,
        running=bool(bits & 2),
        normal=mode == 7 and bool(bits & 1) and bool(safety & 1),
    )


class Reader:
    def __init__(self, sock, stream):
        if request(sock, stream, b"V", struct.pack(">H", 2)) != b"\1":
            raise RuntimeError("RTDE protocol v2 unavailable")
        self.version = struct.unpack(">4I", request(sock, stream, b"v"))
        reply = request(sock, stream, b"O", struct.pack(">d", 500.0) + NAMES)
        if not reply or not reply[0] or reply[1:] != TYPES:
            raise RuntimeError(f"RTDE outputs unavailable {reply!r}")
        self.recipe = reply[0]
        self.stream = stream
        if request(sock, stream, b"S") != b"\1":
            raise RuntimeError("No RTDE output stream")
        sock.settimeout(0.5)

    def read(self):
        tag, body = packet(self.stream)
        if tag != b"U":
            raise RuntimeError("Expected RTDE data")
        return decode(body, self.recipe)


@contextmanager
def rtde():
    with socket.create_connection((STAND, 30004), 3.0) as s, s.makefile("rb") as f:
        yield Reader(s, f)


def read_jaw(sock, stream):
    result = {}
    for key in ("POS", "FLT"):
        sock.sendall(f"GET {key}\n".encode("ascii"))
        parts = stream.readline(64).split()
        if len(parts) != 2 or parts[0] != key.encode():
            raise ValueError("Invalid Robotiq reply")
        result[key] = int(parts[1])
    return result


def jaw_socket():
    return socket.create_connection((STAND, 63352), 1.5)
