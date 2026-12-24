"""Integration check on the simulator host. Uses only the simulation backend."""

import json
import secrets
import sys
import tempfile
import threading
import time
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPCookieProcessor, Request, build_opener

from service.desk.server import Desk, server
from service.projects import CAMS, pack


def test(data):
    desk = Desk(data, "sim")
    token = secrets.token_urlsafe(24)
    with server(desk, 0, token) as staff, server(desk, 0, "", False) as public:
        for host in (staff, public):
            threading.Thread(target=host.serve_forever, daemon=True).start()

        def client(host, role):
            browser = build_opener(HTTPCookieProcessor(CookieJar()))

            def request(path, body=None):
                raw = (
                    body
                    if isinstance(body, bytes)
                    else json.dumps(body).encode()
                    if body is not None
                    else None
                )
                with browser.open(
                    Request(
                        f"http://127.0.0.1:{host.server_port}/{role}/{path}",
                        data=raw,
                        headers={"X-Desk": "1"},
                    )
                ) as f:
                    return (
                        json.load(f)
                        if f.headers["Content-Type"] == "application/json"
                        else f.read()
                    )

            return request

        admin = client(staff, "admin")
        participant = client(public, "team")
        for get in (participant, client(public, "admin"), admin):
            try:
                get("state")
            except HTTPError as exc:
                assert exc.code in [400, 401]
            else:
                raise AssertionError("Expected sign-in")
        admin("login", dict(code=token))
        t = admin("action", dict(op="team", name="WinterLab"))
        participant("login", dict(code=t["code"]))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            (src / "agent.py").write_text("""import sdk
import numpy as np
def run(env):
    o,_=env.reset()
    assert len(o["depth"])==4
    for name,rgb in o["images"].items():
        depth=o["depth"][name]
        assert depth.dtype==np.float32 and depth.shape==rgb.shape[:2]
        assert not depth.flags.writeable and not rgb.flags.writeable
        assert o["camera_info"][name]["depth_aligned_to_rgb"]
    print("winter-ui-ok",flush=True)
    while o["time"]<3:
        o,_,done,expired,_=env.step(sdk.action(o["q"],o["gripper_width"]))
        if done or expired:break
""")
            file = Path(tmp) / "test.zip"
            pack(src, file, "snowmen", t["team"], "agent.py:run", "gym", CAMS)
            p = participant("upload?task=snowmen", file.read_bytes())["project"]
        reply = participant("action", dict(op="join", mode="sim", pid=p, seed=12))
        idx = reply["id"]
        observed = False
        for _ in range(600):
            run = participant("state")["runs"][-1]
            if run["status"] != "running":
                break
            live = participant(f"recent?id={idx}")
            if not observed and live.get("state"):
                observed = participant(f"simframe?id={idx}&cam=left").startswith(
                    b"\x89PNG"
                )
            time.sleep(0.25)
        print("HTTP + Isaac", run, "preview", observed, flush=True)
        assert observed and run["status"] == "done"
        for _ in range(90):
            data = participant(f"review?id={idx}")
            if data["status"] == "complete":
                break
            time.sleep(1)
        assert "winter-ui-ok" in participant(f"recent?id={idx}")["log"]
        assert len(data["cameras"]) == 4 and len(data["events"]) > 0
        out = desk.root / str(idx)
        # Stand logs use JSONL. Include multiple server write chunks.
        events = out / "events.jsonl"
        if not events.exists():
            events.write_bytes(b'{"event":"test"}\n' * 20000)
        for name, source in [("stdout.txt", out / "participant.log"), ("events.jsonl", events)]:
            path = f"file?id={idx}&name={name}&download=1"
            assert participant(path) == source.read_bytes()
            try:
                client(public, "team")(path)
            except HTTPError as exc:
                assert exc.code == 401
            else:
                raise AssertionError("Expected sign-in for logs")
        assert not admin("state")["board"]
        print(
            "PASS. Admin, team, ZIP, real-time preview, logs, 4 camera timelines, events",
            len(data["events"]),
            flush=True,
        )
        public.shutdown()
        staff.shutdown()


if __name__ == "__main__":
    test(Path(sys.argv[1]).resolve())
