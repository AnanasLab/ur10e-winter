"""One UR program, independent gripper transaction IDs and measured feedback."""
from pathlib import Path
from .jog.executor import PROGRAM
from .servo import require

class Channel:
    program = (PROGRAM.replace(b"  # JAW_START", Path(__file__).with_name("jog").joinpath("jaw.script").read_bytes())
               .replace(b"    # JAW_CHECK\n    if actual", b"    if jaw_fault != 0:\n      write_output_float_register(24,jaw_fault)\n      reason = 6\n    elif actual")
               .replace(b"  # JAW_STOP", b"  jaw_exit = True\n  join jaw_worker"))
    def __init__(self):
        self.request = (0,0,0)
        self.beat = 0
        self.last = None
        self.since = None
        self.ready = False

    def send(self, t, prev, step):
        require(self.ready and self.since is None and 0<=step<=255 and abs(step-prev)<=45, "Bad jaw transition")
        self.request = (self.request[0]+1, step, prev)
        self.since = t

    def read(self, row, hw):
        seq, pos, obj, phase, beat = row["jaw"]
        t = row["t"]
        if self.last is None:
            self.last = t
        require(t-self.last < .50, "Stale Robotiq heartbeat")
        if self.since is not None:
            require(t-self.since < 6., "Robotiq command timeout")
        if not beat or not phase or self.beat == beat:
            return False
        require(beat>self.beat and 0<=pos<=255 and 0<=obj<=3 and phase in (1,2,3), "Malformed jaw reply")
        self.beat, self.last = beat, t
        if self.since is None:
            require(abs(pos-hw.pos)<=5 and ((obj==2) == hw.contact) and obj!=1, "Unexpected jaw change")
        self.ready = True
        hw.pos = pos
        token, goal, prev = self.request
        if self.since is None or seq != token or phase != 3:
            return False
        hw.contact = obj==2 and goal>prev
        require(hw.contact or (obj==3 and abs(goal-pos)<=5),"Unconfirmed gripper command")
        self.since = None
        return True
