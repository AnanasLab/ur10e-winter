#!/usr/bin/env python3
"""Loopback HTTP, no external packages for the UI or the offline rehearsal."""

import argparse
import fcntl
import json
import mimetypes
import os
import re
import secrets
import sqlite3
import threading
import time
import traceback
import webbrowser
from contextlib import ExitStack
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from desk import BASE, CAMS, TASKS, VIEWS, Desk, Problem, check, sample, sha
from projects import LIMIT
from runner import Devices, latest_sim, output, recent, review


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, obj, mime="application/json", status=200, extra=None):
        data = (
            obj
            if type(obj) == bytes
            else json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
        )
        self.headers_for(mime, len(data), status, extra)
        self.wfile.write(data)

    def headers_for(self, mime, n, status=200, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "private, no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
        )
        self.send_header("Content-Length", str(n))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def file(self, path, download=False):
        check(path.is_file(), "Файл пока недоступен")
        n = path.stat().st_size
        extra = {"Accept-Ranges": "bytes"}
        if download:
            extra["Content-Disposition"] = 'attachment; filename="' + path.name + '"'
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix in (".md", ".txt", ".py", ".jsonl"):
            mime = "text/plain; charset=utf-8"
        pos, end, status = 0, n - 1, 200
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if m:
            pos = int(m[1])
            end = min(end, int(m[2] or end))
            if pos > end:
                return self.reply({}, status=416)
            extra["Content-Range"] = f"bytes {pos}-{end}/{n}"
            status = 206
        left = end - pos + 1
        self.headers_for(mime, left, status, extra)
        with path.open("rb") as f:
            f.seek(pos)
            while left > 0:
                data = f.read(min(131072, left))
                if not data:
                    break
                self.wfile.write(data)
                left -= len(data)

    def http(self):
        srv = self.server
        d = srv.desk
        post = self.command == "POST"
        host = self.headers.get("Host", "")
        check(
            host
            in (
                f"127.0.0.1:{srv.server_port}",
                f"localhost:{srv.server_port}",
                srv.external,
            ),
            "Неверный адрес",
        )
        if post:
            check(
                self.headers.get("X-Desk") == "1"
                and self.headers.get("Origin", "http://" + host)
                in ("http://" + host, "https://" + host),
                "Неверный источник",
            )
        url = urlsplit(self.path)
        if url.path == "/favicon.ico":
            return self.reply(b"", status=204)
        if url.path == "/":
            return self.reply({}, status=302, extra={"Location": "/team/"})
        m = re.fullmatch("/(admin|team)/(.*)", url.path)
        check(m, "Страница не найдена")
        role, path = m.groups()
        check(role != "admin" or srv.admin, "Панель оператора доступна только локально")
        params = parse_qs(url.query)

        def get(k):
            return params[k][0]

        if not path:
            return self.file(BASE / "static/index.html")
        if path.startswith("static/") and re.fullmatch(r"static/[a-zA-Z0-9._-]+", path):
            if path in ["static/left.jpg", "static/right.jpg", "static/example.mp4"]:
                check(d.mode == "demo")
            return self.file(BASE / path, path.endswith(".zip"))
        cookie = "wd_" + role + str(srv.server_port)
        sid = SimpleCookie(self.headers.get("Cookie", "")).get(cookie)
        user, expiry = srv.sessions.get(sid.value if sid else "", (None, 0))
        if expiry < time.time() or (user == "admin") != (role == "admin"):
            user = None
        if d.mode == "demo" and not user:
            user = "admin" if role == "admin" else "Полюс"
        if post:
            n = int(self.headers.get("Content-Length", 0))
            check(
                0 < n <= (LIMIT if path == "upload" else 8192),
                "Недопустимый размер запроса",
            )
            if path == "login":
                code = json.loads(self.rfile.read(n))["code"].strip()
                who = None
                if role == "admin" and secrets.compare_digest(
                    code.encode(), srv.secret.encode()
                ):
                    who = "admin"
                if role == "team":
                    who = next(
                        (
                            x
                            for x, v in d.s["teams"].items()
                            if v and secrets.compare_digest(sha(code.encode()), v)
                        ),
                        None,
                    )
                check(who, "Неверный код доступа")
                sid = secrets.token_urlsafe(32)
                srv.sessions[sid] = (who, time.time() + 43200)
                flags = "; Secure" if host == srv.external else ""
                return self.reply(
                    {},
                    extra={
                        "Set-Cookie": f"{cookie}={sid}; Path=/{role}/; HttpOnly; SameSite=Strict"
                        + flags
                    },
                )
            if path == "logout":
                if sid:
                    srv.sessions.pop(sid.value, None)
                return self.reply({})
        if not user:
            return self.reply({"error": "Войдите по коду"}, status=401)
        if post:
            if path == "upload":
                check(user != "admin")
                with srv.upload_lock:
                    blob = self.rfile.read(n)
                    check(len(blob) == n, "Неполная загрузка")
                    return self.reply(
                        d.action(user, dict(op="add", task=get("task")), blob)
                    )
            check(path == "action")
            req = json.loads(self.rfile.read(n))
            check(req["op"] != "add")
            return self.reply(d.action(user, req))
        if path == "state":
            return self.reply(d.view(user))
        if path == "sample":
            task = get("task")
            check(task in TASKS and user != "admin")
            return self.reply(
                sample(user, task),
                "application/zip",
                extra={
                    "Content-Disposition": f'attachment; filename="winter-{task}.zip"'
                },
            )
        if path == "frame":
            k = get("cam")
            check(k in VIEWS and d.devices)
            if "raw" in params:
                import cv2

                row = d.devices.src.latest()[k]
                check(row["age"] < 1)
                return self.reply(
                    cv2.imencode(".png", row["rgb"][:, :, ::-1])[1].tobytes(),
                    "image/png",
                )
            stamp, buf = d.devices.cache[k]
            check(time.monotonic() - stamp < 1)
            return self.reply(buf, "image/jpeg")
        if path == "telemetry":
            check(d.devices)
            from runtime.history import encode

            return self.reply(
                encode(
                    {
                        k: {key: v for key, v in row.items() if key != "rgb"}
                        for k, row in d.devices.src.latest().items()
                    }
                ).encode(),
                extra={"Content-Disposition": 'attachment; filename="telemetry.json"'},
            )
        if path in ("example", "examplefile"):
            from types import SimpleNamespace

            sample_view = SimpleNamespace(root=BASE)
            ex = review(sample_view, dict(id="example", mode="sim"))
            if path == "example":
                return self.reply(ex)
            check(get("name") in ex["files"])
            return self.file(BASE / "example" / get("name"), "download" in params)
        idx = int(get("id"))
        if path == "project":
            check(0 < idx <= len(d.s["projects"]))
            p = d.s["projects"][idx - 1]
            check(user in ["admin", p["team"]])
            return self.file(d.root / (p["digest"] + ".zip"), True)
        check(0 < idx <= len(d.s["runs"]))
        r = d.s["runs"][idx - 1]
        public = user not in ["admin", r["team"]]
        check(
            not public
            or (
                r["mode"] == "ranked"
                and d.s["settings"]["publish"]
                and r["status"] == "done"
            ),
            "Нет доступа",
        )
        if path == "recent" and not public:
            return self.reply(recent(d, r))
        if path == "simframe" and not public and r["mode"] == "sim":
            check(get("cam") in CAMS)
            return self.reply(latest_sim(d, idx, get("cam")), "image/png")
        if path == "review":
            return self.reply(review(d, r, public))
        if path == "file":
            name = get("name")
            if re.fullmatch("video/(" + "|".join(VIEWS) + ")\\.(mp4|jsonl)", name):
                check((output(d, idx) / "video/summary.json").exists())
            else:
                check(
                    not public
                    and name
                    in (
                        "events.jsonl",
                        "summary.json",
                        "video/summary.json",
                        "0/result.json",
                        "0/session/0001.sqlite",
                        "stdout.txt",
                    )
                )
            target = (
                d.root / (str(idx) + ".txt")
                if name == "stdout.txt"
                else output(d, idx) / name
            )
            return self.file(target, "download" in params)
        self.reply({}, status=404)

    def do_GET(self):
        try:
            self.connection.settimeout(45)
            self.http()
        except (ConnectionError, TimeoutError):
            pass
        except (
            Problem,
            KeyError,
            ValueError,
            TypeError,
            AttributeError,
            IndexError,
            sqlite3.Error,
        ) as e:
            self.reply(
                {"error": str(e) if isinstance(e, Problem) else "Данные недоступны"},
                status=400,
            )
        except Exception:
            traceback.print_exc()
            self.reply({"error": "Ошибка сервера"}, status=500)

    do_POST = do_GET


def server(d, port, secret, admin=True, external=None):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.sessions = {}
    srv.desk, srv.secret, srv.admin, srv.external = d, secret, admin, external
    srv.upload_lock = threading.Lock()
    return srv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demo", "sim", "stand"], default="demo")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument(
        "--public-host", help="Host of HTTPS reverse proxy to participant port +1"
    )
    parser.add_argument("--winter", type=Path)
    parser.add_argument("--open", action="store_true")
    a = parser.parse_args()
    os.umask(0o077)
    data = a.data or BASE.parent.parent / "work" / ("desk-" + a.mode)
    data.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (data / "desk.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    winter = a.winter.resolve() if a.winter else None
    if a.mode != "demo":
        check(
            winter and (winter / "run").exists(),
            "Укажите --winter с установкой Winter-30",
        )
        check(
            (winter / "service/projects.py").read_bytes()
            == (BASE / "projects.py").read_bytes(),
            "Версия формата Winter не совпадает",
        )
    else:
        check(not winter and not a.public_host)
    secret = secrets.token_urlsafe(22)
    d = Desk(data, a.mode, winter)
    addr = f"http://127.0.0.1:{a.port}/"
    with ExitStack() as stack:
        srv = stack.enter_context(server(d, a.port, secret))
        if a.mode != "demo":
            part = stack.enter_context(server(d, a.port + 1, "", False, a.public_host))
            threading.Thread(target=part.serve_forever, daemon=True).start()
            print("Код оператора на этот сеанс", secret, flush=True)
        if a.mode == "stand":
            import service.dispatch

            check(
                Path(service.dispatch.__file__).resolve().parent.parent == winter,
                "Используйте Winter/run",
            )
            from backends.real import Observer

            d.devices = Devices(
                stack.enter_context(
                    Observer(
                        recording=d.root / ("stand-" + str(time.time_ns()) + ".sqlite")
                    )
                )
            )
        print(addr + "admin/", addr + "team/", a.mode, flush=True)
        if a.open:
            webbrowser.open(addr + "admin/")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
            if a.mode != "demo":
                part.shutdown()
            with d.lock:
                for stop in d.signals.values():
                    stop.set()
            while d.signals:
                time.sleep(0.1)


if __name__ == "__main__":
    main()
