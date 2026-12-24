"""Exercise exactly the byte protocol consumed by the Mac viewer."""

import struct, json, subprocess, time, io
from PIL import Image


def main():
    with subprocess.Popen(
        ["./run", "-m", "sorbonne_control.manual"], stdin=-1, stdout=-1
    ) as proc:

        def cmd(*args):
            proc.stdin.write((json.dumps(args) + "\n").encode())
            proc.stdin.flush()

        def receive(state, view=None):
            deadline = time.monotonic() + 140
            while time.monotonic() < deadline:
                n, m = struct.unpack("!II", proc.stdout.read(8))
                rec = json.loads(proc.stdout.read(n))
                assert rec["limit_s"] == 420
                assert abs(rec["time_s"] - rec["tick"] / 125) < 1e-9
                if m:
                    img = Image.open(io.BytesIO(proc.stdout.read(m)))
                    img.load()
                    assert img.width == 1024
                    cmd("ack")
                if rec["state"] == state and (
                    view is None or (view == rec["view"] and m)
                ):
                    print(
                        rec["mode"],
                        state,
                        rec["tick"],
                        rec["view"],
                        rec["width"],
                        m,
                        rec["result"],
                        flush=True,
                    )
                    return rec
            raise TimeoutError(state)

        try:
            for i, mode in enumerate(("ring", "tree")):
                cmd("start", "gifts", i, False)
                start = receive("ready", 1)
                assert (
                    start["mode"] == mode
                    and start["seed"] == i
                    and start["maximum"] == 7
                )
                for index in (2, 3, 0):
                    cmd("camera", index)
                    receive("ready", index)
                cmd("play")
                receive("play")
                for _ in range(6):
                    cmd("keys", "x")
                    time.sleep(0.05)
                cmd("keys")
                cmd("camera", 1)
                receive("play", 1)
                cmd("finish")
                res = receive("end", 1)
                assert (
                    res["result"]["score"] == 0
                    and res["result"]["status"] == "finished"
                    and res["tick"] >= 250
                )
        finally:
            cmd("exit")
            proc.wait(timeout=60)
        assert proc.returncode == 0


if __name__ == "__main__":
    main()
