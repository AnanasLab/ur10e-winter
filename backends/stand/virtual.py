"""Private URSim and a simulated jaw. The only transport is Unix sockets."""
from pathlib import Path
from contextlib import contextmanager
import socket, subprocess, tempfile, time
from .servo import require, register
from .jog.executor import Link, check_tcp
from .jog.motion import feedback
from contextlib import ExitStack


@contextmanager
def sandbox(output):
    def docker(*args):
        return subprocess.check_output(["docker",*args],text=True,timeout=45).strip()
    src=Path(__file__).resolve().parents[2]/"tests/virtual"
    with tempfile.TemporaryDirectory() as temp:
        cid=docker("run","--pull=never","-d","--network","none","--hostname","ursim",
                   "--add-host","ursim:127.0.0.1","-e","ROBOT_MODEL=UR10","universalrobots/ursim_e-series:5.22")
        bridge=None
        try:
            require(docker("inspect","-f","{{.HostConfig.NetworkMode}}",cid)=="none","URSim isolation")
            import os
            bridge=docker("run","--pull=never","-d","--network","container:"+cid,
                          "--user",f"{os.getuid()}:{os.getgid()}","-v",f"{src}:/src/ursim:ro",
                          "-v",f"{temp}:/io","python:3.11-slim-bookworm","python","-B","/src/ursim/bridge_sim.py")
            until=time.monotonic()+145
            while not all((Path(temp)/str(k)).is_socket() for k in (30002,30004)):
                if time.monotonic()>until or docker("inspect","-f","{{.State.Running}}",bridge)!="true":
                    raise RuntimeError("URSim startup failed")
                time.sleep(1)
            yield Path(temp)
        finally:
            for name,container in [("bridge",bridge),("ursim",cid)]:
                if container:
                    with (output/(name+".log")).open('w') as log:
                        subprocess.run(["docker","logs","--tail","45",container],stdout=log,stderr=log)
                    subprocess.run(["docker","rm","-f",container],stdout=subprocess.DEVNULL,check=True)


class Virtual:
    def __init__(self,io):
        self.io=io
        self.pos=register(0.)
        self.contact=False

    def connect(self,port):
        require(port in (30002,30004),"Invalid simulation channel")
        s=socket.socket(socket.AF_UNIX)
        s.settimeout(2.)
        s.connect(str(self.io/str(port)))
        return s

    def stationary(self):
        with ExitStack() as stack:
            link=Link(stack,self.connect,read_only=True)
            for _ in range(10):
                r=link.sample()
                require(not r["running"] and max(abs(r["v"]))<.001,"URSim busy")
            check_tcp(r,feedback(r["q"],self.pos),link.socket)
            return r["q"]

    def move_jaw(self,q,step):
        self.pos=step

    def check(self):
        pass
