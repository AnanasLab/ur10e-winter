"""Local protocol fixture within the networkless URSim namespace."""
import socketserver, threading, time
from pathlib import Path

class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        r = self.server.values
        scenario = Path("/io/jaw-case")
        case = scenario.read_text().strip() if scenario.exists() else ""
        if case:
            self.server.actual = 48
            r.update(POS=48,PRE=48,GTO=0,OBJ=0,FLT=0,SPE=12,FOR=0)
        commanded = False
        reads = 0
        for line in self.rfile:
            parts = line.decode().strip().split()
            dt = time.monotonic()-self.server.stamp
            self.server.stamp = time.monotonic()
            if commanded and parts == ["GET","GTO"]:
                reads += 1
            if r["GTO"] and not (commanded and (case in ("never","fault") or (case=="lag" and reads==0))):
                d = r["PRE"]-self.server.actual
                self.server.actual += max(-dt*130,min(dt*130,d))
                r["POS"] = round(self.server.actual)
                r["OBJ"] = 3 if r["POS"]==r["PRE"] else 0
            if len(parts)==2 and parts[0]=="GET":
                key=parts[1]
                value = r[key]
                if commanded:
                    if key == "GTO" and (case == "never" or (case == "lag" and reads == 1)):
                        value = 0
                    if case == "fault" and key == "FLT":
                        value = 14
                    if case == "lost" and key == "GTO" and reads >= 3:
                        value = 0
                self.wfile.write(f"{key} {value}\n".encode())
            elif len(parts)==3 and parts[0]=="SET":
                key=parts[1]
                r["PRE" if key=="POS" else key]=int(parts[2])
                if case:
                    if key=="GTO" and r["GTO"]==1:
                        commanded=True
                    with Path("/io/jaw-writes").open("a") as f:
                        print(key,parts[2],file=f)
                self.wfile.write(b"ack")
                print("jaw", parts[1:],flush=True)
            else:
                print("bad request",parts,flush=True)
                break

def start():
    server=socketserver.TCPServer(("127.0.0.1",63352),Handler)
    server.stamp=time.monotonic()
    server.actual=226
    server.values=dict(ACT=1,STA=3,FLT=0,POS=226,PRE=226,OBJ=3,GTO=1,COU=0,FOR=0,SPE=12)
    threading.Thread(target=server.serve_forever,daemon=True).start()
