"""Private simulation over SSH stdio. No station imports, services or network listeners."""

import json, os, struct, sys, time
import threading, queue
import cv2
from sorbonne import CAMERAS
from .gifts import Gifts
from .tasks import make
from .environment import Env, ticks
from .control import DT
from sorbonne.model import gap


def commands(q):
    try:
        buf = b""
        while True:
            data = os.read(0, 4096)
            if not data:
                return
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                cmd = json.loads(line)
                if cmd == ["exit"]:
                    return
                q.put(cmd)
    finally:
        q.put(["exit"])


def send(meta, img=None):
    packet = b""
    if img is not None:
        h, w = img.shape[:2]
        frame = cv2.resize(
            img, (1024, round(h * 1024 / w)), interpolation=cv2.INTER_AREA
        )
        packet = cv2.imencode(
            ".jpg", frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 84]
        )[1].tobytes()
    raw = json.dumps(meta, allow_nan=False).encode()
    sys.stdout.buffer.write(struct.pack("!II", len(raw), len(packet)) + raw + packet)
    sys.stdout.buffer.flush()


def main():
    cv2.setNumThreads(1)
    limit_tick = ticks(Gifts.DEFAULT_LIMIT_S)
    inbox = queue.SimpleQueue()
    threading.Thread(target=commands, args=(inbox,), daemon=True).start()
    valid = set("wasdrfqexc") | {"left", "right", "up", "down", "space", "shift"}
    with Env(
        engine="isaac", quality="rtx-speed", views=CAMERAS, asynchronous_camera=True
    ) as env:
        view = 1
        state = "init"
        task = None
        busy = False
        stamp = None
        held = set()
        last = 0.0
        result = None
        last_sent = 0.0
        deadline = time.monotonic()
        while True:
            now = time.monotonic()
            while not inbox.empty():
                cmd = inbox.get()
                if not cmd:
                    continue
                action = cmd[0]
                if action == "exit":
                    return
                if action == "ack":
                    busy = False
                if action == "camera" and cmd[1] in range(4):
                    view = cmd[1]
                if action == "start" and state in ("init", "end"):
                    mode, seed, demo = cmd[1:]
                    task = make(mode, seed, demo=demo)
                    env.capture_enabled = True
                    env.reset(task.props())
                    task.attach(env)
                    result = None
                    held.clear()
                    stamp = None
                    state = "ready"
                    deadline = time.monotonic()
                if action == "play" and state == "ready":
                    state = "play"
                if action == "keys" and state == "play":
                    held = valid.intersection(cmd[1:])
                    last = time.monotonic()
                if action == "finish" and state in ("ready", "play"):
                    state = "settling"
            if state == "play":
                if now - last > 0.24:
                    held.clear()
                env.advance(keys=held)
                if task.terminal or env.tick >= limit_tick:
                    state = "settling"
            if state == "settling":
                held.clear()
                env.capture_enabled = False
                result = task.finish(
                    env, "time_limit" if env.tick >= limit_tick else "finished"
                )
                result.pop("events_500hz", None)
                if env.future:
                    env.future.result()
                rgb = env.scene.capture(
                    *env.scene.exposure(env.controller.frames)
                )
                env.latest = (env.tick, env.controller.x[:6].copy(), rgb)
                state = "end"
                stamp = None
            if task and now - last_sent >= 0.06:
                meta = dict(
                    mode=task.mode,
                    seed=task.seed,
                    tick=env.tick,
                    time_s=env.tick * DT,
                    limit_s=Gifts.DEFAULT_LIMIT_S,
                    view=view,
                    state=state,
                    width=gap(env.controller.frames),
                    maximum=result["maximum"] if result else 0,
                    result=result,
                    blocked=env.controller.blocked,
                    why=str(env.controller.why or ""),
                )
                img = None
                if not busy and env.latest and (env.latest[0], view) != stamp:
                    stamp = env.latest[0], view
                    img = env.latest[2][CAMERAS[view]]
                    busy = True
                send(meta, img)
                last_sent = now
            deadline = max(deadline + DT, time.monotonic())
            time.sleep(max(0.0, deadline - time.monotonic()))


if __name__ == "__main__":
    try:
        main()
    except (BrokenPipeError, KeyboardInterrupt):
        pass
