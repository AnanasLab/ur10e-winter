"""Inside the URSim network namespace only. No Internet or station route."""

import socket, sys, threading, select, time

sys.path.insert(0, "/src/ursim")
from loopback import connect, startup

if startup().upper() not in ("UR10", "UR10E"):
    raise RuntimeError("model")
# Deliberately start at the former J5, about 0.12 rad away from Winter HOME.
# The organizer adapter must recover before the first participant observation.
init = b"def simulated_setup():\n  set_tcp(p[0.0,0.0,0.2405,0.0,0.0,0.0])\n  movej([1.57080126,-1.57075103,1.57077915,1.17809598,1.69079638,3.14158249],a=1.0,v=1.0)\nend\n"
with connect(30002) as s:
    s.sendall(init)
    time.sleep(9)


def relay(wire, port):
    try:
        forward(wire, port)
    except (BrokenPipeError, ConnectionResetError):
        # A reader may close while the last RTDE output is in flight.
        pass


def forward(wire, port):
    with wire, connect(port) as robot:
        while True:
            ready = select.select([wire, robot], [], [], 120)[0]
            if not ready:
                return
            for src in ready:
                chunk = src.recv(16384)
                if not chunk:
                    return
                (wire if src is robot else robot).sendall(chunk)


def listen(port):
    with socket.socket(socket.AF_UNIX) as server:
        server.bind("/io/" + str(port))
        server.listen()
        while True:
            threading.Thread(
                target=relay, args=(server.accept()[0], port), daemon=True
            ).start()


import robotiq
robotiq.start()
threading.Thread(target=listen, args=(30002,), daemon=True).start()
listen(30004)
