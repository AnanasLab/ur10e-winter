"""Desk adapters for Winter-30. Hardware imports happen only with --stand."""

import json
import os
import signal as signals
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing

from desk import VIEWS, check, sha, validate


def output(d, i):
    return d.root / str(i)


def archive(d, i):
    return output(d, i) / "0/session/0001.sqlite"


def connection(path):
    return closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.25))


def latest_sim(d, i, k):
    with connection(archive(d, i)) as db:
        return db.execute(
            "select rgb from samples where stream=? order by t desc limit 1", (k,)
        ).fetchone()[0]


def sim_trace(db, out):
    with connection(db) as con, (out / "events.jsonl").open("w") as f:
        last = -1
        for kind, t, meta in con.execute(
            "select stream,t,meta from samples where stream in ('state','action') order by t"
        ):
            if kind == "state":
                if t - last < 0.045:
                    continue
                last = t
            item = json.loads(meta)
            print(json.dumps(dict(event=kind, t=t, **item)), file=f)


def execute(d, r, p, stop, started):
    i = r["id"]
    out = output(d, i)
    project = d.root / (p["digest"] + ".zip")
    check(sha(project.read_bytes()) == p["digest"], "Контрольная сумма изменилась")
    if d.mode == "demo":
        if r["mode"] != "sim":
            started()
        stop.wait(4 if r["mode"] == "sim" else 12)
        return dict(
            message="Демонстрация прервана"
            if stop.is_set()
            else "Демонстрация без исполнения кода"
        )
    if r["mode"] != "sim":
        check(d.mode == "stand" and d.devices, "Стенд не подключён")
        return d.devices.run(out, project, p, stop, started)
    db = archive(d, i)
    log = d.root / (str(i) + ".log")
    cmd = [
        "bash",
        str(d.winter / "run"),
        "-m",
        "service.dispatch",
        str(project),
        str(out),
        "--backend",
        "isaac",
        "--seed",
        str(r["seed"]),
        "--limit",
        "420",
    ]
    with log.open("xb") as f:
        proc = subprocess.Popen(
            cmd,
            cwd=d.winter,
            stdout=f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=dict(os.environ, WINTER_DESK_LOG=str(d.root / (str(i) + ".txt"))),
        )
        clock = False
        while proc.poll() is None:
            if stop.wait(0.2):
                try:
                    os.killpg(proc.pid, signals.SIGTERM)
                    try:
                        proc.wait(8)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signals.SIGKILL)
                        proc.wait()
                except ProcessLookupError:
                    pass
                return dict(message="Остановлено")
            if not clock and db.exists():
                started()
                clock = True
    report = out / "summary.json"
    if not report.exists():
        raise RuntimeError("Isaac Sim не завершил запуск. Проверьте журнал.")
    result = json.loads(report.read_text())
    check(result["sha256"] == p["digest"], "Проект изменился")
    ep = result["episodes"][0]
    if proc.returncode:
        raise RuntimeError(ep.get("status", "Ошибка Isaac Sim"))
    if db.exists():

        def export():
            try:
                sim_trace(db, out)
                with (out / "video.log").open("w") as f:
                    subprocess.run(
                        [
                            sys.executable,
                            str(d.winter / "video/winter_video.py"),
                            str(db),
                            str(out / "video"),
                        ],
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
            except Exception as exc:
                (out / "export-error.txt").write_text(str(exc))

        threading.Thread(target=export, daemon=False).start()
    return dict(score=ep.get("score"), maximum=ep.get("maximum"), message=ep["status"])


class Devices:
    def __init__(self, src):
        self.src = src
        self.cache = {}
        self.start = None
        threading.Thread(target=self.preview, daemon=True).start()

    def preview(self):
        import cv2

        while not self.src.stopped:
            for k, row in self.src.latest().items():
                if k not in VIEWS or row["age"] > 1:
                    continue
                rgb = row["rgb"]
                if rgb.shape[1] > 960:
                    rgb = cv2.resize(
                        rgb, (960, round(960 * rgb.shape[0] / rgb.shape[1]))
                    )
                ok, buf = cv2.imencode(
                    ".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80]
                )
                if ok:
                    self.cache[k] = (row["t"], buf.tobytes())
            time.sleep(0.16)

    def info(self):
        from sorbonne_control.control import HOME

        rows = self.src.latest()
        state = rows.get("state", {})
        q = list(map(float, state.get("q", [])))
        normal = bool(
            state.get("normal")
            and state.get("safety_bits") == 1
            and 0 <= state["age"] <= 0.04
        )
        feeds = [
            k
            for k in VIEWS
            if k in rows and 0 <= rows[k]["age"] <= 0.35 and k not in self.src.errors
        ]
        archive = self.src.archive
        recording = bool(archive and not archive.error and not archive.closed)
        return dict(
            ready=bool(
                normal
                and recording
                and len(feeds) == 5
                and not self.src.stopped
                and not self.src.errors
            ),
            normal=normal,
            recording=recording,
            cameras=feeds,
            q=q,
            home=bool(q and max(abs(HOME[:6] - q)) < 0.002),
            errors=list(self.src.errors),
        )

    def run(self, out, project, p, stop, started):
        # Same Winter hardware, isolated process, HOME procedure and motion checks as dispatch.
        from functools import partial

        from backends.stand.hardware import Hardware
        from runtime.history import encode
        from runtime.stand import Proxy
        from service.worker import Project
        from video.winter_video import schedule

        blob = project.read_bytes()
        check(sha(blob) == p["digest"] and not stop.is_set(), "Допуск отменён")
        root = out / "project"
        meta = validate(blob, root)
        check(all(meta[k] == p[k] for k in ("team", "task", "entry", "cameras")))
        run = out.name
        a = self.src.archive
        export = partial(schedule, a.path, out, run)
        result = dict(
            sha256=p["digest"],
            team=p["team"],
            backend="real",
            ranked=False,
            task=p["task"],
        )
        with (out / "events.jsonl").open("x") as stream:

            def log(event, **fields):
                if event == "start":
                    fields["epoch"] = time.monotonic()
                    row = self.src.latest().get("state", {})
                    if row.get("controller_s") is not None:
                        fields["clock_offset"] = row["t"] - row["controller_s"]
                    started()
                print(encode(dict(event=event, **fields)), file=stream, flush=True)

            a.put("attempt", time.monotonic(), dict(project=meta, run=run))
            try:
                hw = Hardware(self.src, meta["cameras"])
                with Project(root) as proc:
                    proc.archive = a
                    proxy = Proxy(hw, meta["cameras"], 420, log)
                    proxy.closed = stop
                    result.update(proxy.run(proc, meta["mode"]))
                    if (
                        meta["mode"] == "gym"
                        and proxy.terminal_obs is not None
                        and not proxy.terminal_pending
                    ):
                        expired = result["termination"] == "time_limit"
                        proc.terminal(
                            proxy.terminal_obs,
                            (
                                0.0,
                                not expired,
                                expired,
                                dict(
                                    proxy.step_info,
                                    status=result["termination"],
                                    score=None,
                                ),
                            ),
                        )
                result.update(status="finished")
                a.put(
                    "result",
                    time.monotonic(),
                    dict(run=run, **result),
                    on_commit=export,
                )
                return dict(message=result["termination"])
            except BaseException as e:
                result.update(status="aborted", reason=str(e)[:500])
                a.put(
                    "abort",
                    time.monotonic(),
                    dict(run=run, error=result["reason"]),
                    on_commit=export,
                )
                raise
            finally:
                (out / "summary.json").write_text(encode(result))


def recent(d, r):
    i = r["id"]
    log = d.root / (str(i) + ".txt")
    result = {}
    if log.exists():
        result["log"] = log.read_bytes()[-20000:].decode(errors="replace")
    if r["mode"] == "sim" and archive(d, i).exists():
        try:
            with connection(archive(d, i)) as con:
                for t, m in con.execute(
                    "select t,meta from samples where stream='state' order by t desc limit 1"
                ):
                    result.update(t=t, state=json.loads(m))
        except sqlite3.Error:
            pass
    return result


def review(d, r, public=False):
    out = output(d, r["id"])
    video = out / "video"
    files = []
    if not public:
        for name in (
            "summary.json",
            "events.jsonl",
            "0/result.json",
            "0/session/0001.sqlite",
            "video/summary.json",
            "stdout.txt",
        ):
            path = (
                out / name if name != "stdout.txt" else d.root / (str(r["id"]) + ".txt")
            )
            if path.is_file():
                files.append(name)
    status = "none"
    cameras = {}
    if (video / "summary.json").exists():
        status = json.loads((video / "summary.json").read_text())["status"]
        for k in VIEWS:
            times = video / (k + ".jsonl")
            if (video / (k + ".mp4")).is_file() and times.is_file():
                files.extend(["video/" + k + ".mp4", "video/" + k + ".jsonl"])
                cameras[k] = [
                    json.loads(line)["t"]
                    for line in times.read_text().splitlines()
                    if line.strip()
                ]
    elif (out / "export-error.txt").exists():
        status = "failed"
    elif (out / "video.log").exists():
        status = "pending"
    events = []
    epoch = 0
    offset = None
    if (out / "events.jsonl").exists():
        with (out / "events.jsonl").open() as f:
            for line in f:
                try:
                    v = json.loads(line)
                except ValueError:
                    continue
                if v["event"] == "start":
                    epoch = v["epoch"]
                    offset = v.get("clock_offset")
                if not public and v["event"] in [
                    "state",
                    "action",
                    "decision",
                    "motion",
                    "tracking_fault",
                ]:
                    t = v.get("t", 0)
                    if epoch and v["event"] in ["motion", "tracking_fault"]:
                        if offset is None:
                            continue
                        t = max(0, t + offset - epoch)
                    cmd = v.get("command") or v.get("request") or {}
                    events.append(
                        [
                            t,
                            v.get("q"),
                            v.get("width", v.get("gripper_width")),
                            v.get("rejected")
                            or v.get("reason")
                            or v.get("why")
                            or ("блокировка" if v.get("motion_blocked") else ""),
                            cmd.get("q_target"),
                            cmd.get("gripper_width"),
                        ]
                    )
    if not epoch and r["mode"] != "sim":
        epoch = min((t[0] for t in cameras.values() if t), default=0)
    return dict(
        files=files,
        status=status,
        events=sorted(events, key=lambda e: e[0]),
        epoch=epoch,
        cameras=cameras,
    )
