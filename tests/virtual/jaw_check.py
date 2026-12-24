"""Five Robotiq reply sequences in network-isolated URSim only."""
from pathlib import Path
import sys
import time

from backends.stand.channel import Channel
from backends.stand.jog import executor
from backends.stand.servo import Servo
from backends.stand.virtual import sandbox, Virtual


def check(io, case, expected):
    (io / "jaw-case").write_text(case)
    writes = io / "jaw-writes"
    writes.write_text("")
    hw = Virtual(io)
    hw.pos = 48
    q = hw.stationary()
    planner = Servo()
    channel = Channel()

    def control(row, age):
        channel.read(row, hw)
        if channel.ready and not channel.request[0]:
            channel.send(row["t"], hw.pos, 93)
        if age > 3 or (channel.request[0] and channel.since is None):
            return None
        return ()

    try:
        planner.prepare(q, hw.pos, q.copy())
        executor.session(hw.connect, hw.pos, control, lambda *args: None,
                         planner=planner, jaw=channel)
    except RuntimeError as error:
        if not expected or expected not in str(error):
            raise
        print(case, error, flush=True)
    else:
        assert not expected and abs(hw.pos - 93) <= 5 and channel.since is None
        print(case, "confirmed", flush=True)
    finally:
        planner.close()
    commands = ["SPE 12", "FOR 0", "POS 93", "GTO 1"]
    if expected:
        commands.append("GTO 0")
    assert writes.read_text().splitlines() == commands, writes.read_text()


if __name__ == "__main__":
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    with sandbox(output) as io:
        for case, reason in [
            ("normal", None),
            ("lag", None),
            ("never", "нет подтверждения запуска (GTO)"),
            ("lost", "потеря подтверждения движения (GTO)"),
            ("fault", "FLT=0x0E"),
        ]:
            check(io, case, reason)
            time.sleep(.25)
