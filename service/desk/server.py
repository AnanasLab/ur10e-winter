#!/usr/bin/env python3
"""Loopback HTTP, no external packages for the UI or the offline rehearsal."""

import argparse
import fcntl
import json
import mimetypes
import os
import re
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

from service.desk.runner import latest_sim, output, recent, review
from service.desk.state import (
    BASE,
    CAMS,
    TASKS,
    VIEWS,
    WINTER,
    Desk,
    Problem,
    check,
    kit,
    sample,
    sha,
)
from service.projects import LIMIT
from service.desk.access import REMEMBER, short_code
from service.desk.lan import TeamHTTPS, interface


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
        if isinstance(srv, TeamHTTPS):
            check(host == srv.external, "Неверный адрес")
            if post:
                check(self.headers.get("Origin") == "https://" + host, "Неверный источник")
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
        if path == "static/kit.zip":
            return self.reply(
                kit(),
                "application/zip",
                extra={"Content-Disposition": 'attachment; filename="Winter-kit.zip"'},
            )
        if path in ("static/PLATFORM.md", "static/spec.json"):
            return self.file(
                WINTER / ("PLATFORM.md" if path.endswith(".md") else "sdk/spec.json"),
                True,
            )
        if path.startswith("static/") and re.fullmatch(r"static/[a-zA-Z0-9._-]+", path):
            if path in ["static/left.jpg", "static/right.jpg", "static/example.mp4"]:
                check(d.mode == "demo")
            return self.file(BASE / path, path.endswith(".zip"))
        cookie = "wd_" + role + str(srv.server_port)
        sid = SimpleCookie(self.headers.get("Cookie", "")).get(cookie)
        sid = sid.value if sid else ""
        user = d.access.identify(srv, role, sid)
        flags = "; Secure" if host == srv.external else ""
        cookie_flags = f"; Path=/{role}/; HttpOnly; SameSite=Strict" + flags
        if post:
            n = int(self.headers.get("Content-Length", 0))
            cap = LIMIT if path == "upload" else (1048576 if user == "admin" else 8192)
            check(0 < n <= cap, "Недопустимый размер запроса")
            if path in ("login", "password"):
                change = path == "password"
                if change:
                    check(user == "admin" and d.mode != "demo", "Нужен вход оператора")
                fields = json.loads(self.rfile.read(n))
                sid, remember = d.access.authenticate(srv, role, self.client_address[0], fields, change)
                age = f"; Max-Age={REMEMBER}" if remember else ""
                return self.reply({}, extra={"Set-Cookie": f"{cookie}={sid}{cookie_flags}{age}"})
            if path == "logout":
                self.rfile.read(n)
                d.access.logout(srv, sid)
                return self.reply({}, extra={"Set-Cookie": f"{cookie}={cookie_flags}; Max-Age=0"})
        if not user:
            return self.reply({"error": "Войдите по коду"}, status=401)
        if post:
            if path == "upload":
                check(user != "admin")
                with srv.upload_lock:
                    blob = self.rfile.read(n)
                    check(len(blob) == n, "Неполная загрузка")
                    with d.lock:
                        check(d.access.identify(srv, role, sid) == user, "Войдите заново")
                        result = d.action(user, dict(op="add", task=get("task")), blob)
                    return self.reply(result)
            check(path == "action")
            req = json.loads(self.rfile.read(n))
            check(req["op"] != "add")
            with d.lock:
                check(d.access.identify(srv, role, sid) == user, "Войдите заново")
                result = d.action(user, req)
            return self.reply(result)
        if path in ("roster", "invite", "qr"):
            check(user == "admin", "Только оператор")
            with d.lock:
                state = d.s
                if path == "roster":
                    data = dict(members=state.get("members", []), teams=list(state["teams"]),
                                version=state.get("rosterVersion", 0),
                                issued=list(state.get("invitations", {})))
                else:
                    name = get("team")
                    check(name in state["teams"])
                    code = d.access.invitation(state, name)
                    check(code, "Старый код нельзя показать. Выпустите новый.")
                    data = dict(code=code, url=d.team_url)
            if path != "qr":
                return self.reply(data)
            import cv2
            check(d.team_url and d.team_url.startswith("https://"), "Укажите адрес кабинета")
            qr = cv2.QRCodeEncoder_create().encode(d.team_url + "#join=" + code)
            qr = cv2.copyMakeBorder(qr, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
            qr = cv2.resize(qr, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
            return self.reply(cv2.imencode(".png", qr)[1].tobytes(), "image/png")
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
        if path in ("frame", "telemetry"):
            with d.lock:
                devices = d.devices
                check(devices and not d.switching, "Стенд отключён")
        if path == "frame":
            k = get("cam")
            check(k in VIEWS)
            if user != "admin":
                choices = {"raw": "rgb", "depth": "depth", "colors": "colors"}
                selected = [k for k in choices if k in params]
                check(len(selected) <= 1 and all(params[k] == ["1"] for k in selected))
                kind = choices[selected[0]] if selected else "preview"
                image = devices.pictures.read(k, kind, params.get("pic", [None])[0])
                if image is None:
                    return self.reply(b"", "text/plain", status=404)
                if kind in ("preview", "colors"):
                    return self.reply(image, "image/jpeg")
                name = k + ("-depth-mm.png" if kind == "depth" else "-rgb.png")
                return self.reply(image, "image/png", extra={
                    "Content-Disposition": f'attachment; filename="{name}"'
                })
            if "raw" in params:
                import cv2

                row = devices.src.latest()[k]
                check(row["age"] < 1)
                return self.reply(
                    cv2.imencode(".png", row["rgb"][:, :, ::-1])[1].tobytes(),
                    "image/png",
                )
            stamp, buf = devices.cache[k]
            check(time.monotonic() - stamp < 1)
            return self.reply(buf, "image/jpeg")
        if path == "telemetry":
            check(user == "admin")
            from runtime.history import encode

            return self.reply(
                encode(
                    {
                        k: {key: v for key, v in row.items() if key not in ("rgb", "depth")}
                        for k, row in devices.src.latest().items()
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
                output(d, idx) / "participant.log"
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


def server(d, port, secret, admin=True, external=None, *, lan=None, cert=None, key=None):
    if lan is None:
        srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    else:
        check(not admin and not secret and d.mode != "demo" and cert and key)
        srv = TeamHTTPS(lan, port, Handler, cert, key)
        external = f"{lan.ip}:{srv.server_port}"
    srv.sessions = {}
    srv.desk, srv.secret, srv.admin, srv.external = d, secret, admin, external
    srv.upload_lock = threading.Lock()
    return srv


def default_data(base, mode):
    """Adopt the legacy installation atomically, retaining ZIPs and recordings."""
    if mode == "demo":
        return base / "demo"
    shared = base / "shared"
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (base / ".migration.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        existing = [
            base / name
            for name in ("shared", "sim", "stand")
            if (base / name / "desk.sqlite").is_file()
        ]
        check(
            len(existing) < 2,
            "Найдено несколько баз WinterDesk. Выберите источник через --data. Данные не изменены.",
        )
        if existing and existing[0] != shared:
            old = existing[0]
            with (old / "desk.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                check(
                    not shared.exists(),
                    "Каталог shared уже существует. Проверьте путь к данным.",
                )
                old.rename(shared)
        shared.mkdir(mode=0o700, exist_ok=True)
    return shared


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demo", "sim", "stand"], default="sim")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--port", type=int, default=8891)
    parser.add_argument("--team-lan", type=interface, metavar="IP/PREFIX")
    parser.add_argument("--team-cert", type=Path)
    parser.add_argument("--team-key", type=Path)
    parser.add_argument(
        "--public-host", help="Host of HTTPS reverse proxy to participant port +1"
    )
    parser.add_argument("--open", action="store_true")
    a = parser.parse_args()
    if any((a.team_lan, a.team_cert, a.team_key)):
        if not all((a.team_lan, a.team_cert, a.team_key)) or a.mode == "demo" or a.public_host:
            parser.error("Use --team-lan, --team-cert and --team-key together in stand/sim mode without --public-host")
    os.umask(0o077)
    data = a.data or default_data(WINTER / "runs" / "desk", a.mode)
    data.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = (data / "desk.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if a.mode == "demo":
        check(not a.public_host, "Демо доступно только локально")
    else:
        import service.projects

        check(
            Path(service.projects.__file__).resolve().parents[1] == WINTER,
            "Проверьте PYTHONPATH",
        )
    secret = short_code()
    d = Desk(data, a.mode)
    addr = f"http://127.0.0.1:{a.port}/"
    with ExitStack() as stack:
        srv = stack.enter_context(server(d, a.port, secret))
        guests = []
        if a.mode != "demo":
            guests.append(stack.enter_context(server(d, a.port + 1, "", False, a.public_host)))
            if a.team_lan:
                guests.append(stack.enter_context(server(
                    d, a.port + 1, "", False, lan=a.team_lan, cert=a.team_cert, key=a.team_key
                )))

            external = f"{a.team_lan.ip}:{a.port + 1}" if a.team_lan else a.public_host
            d.team_url = f"https://{external}/team/" if external else None
            if not d.access.password():
                print("Код оператора на этот сеанс", secret, flush=True)
            else:
                print("Используйте пароль оператора", flush=True)
        if a.mode == "stand":
            import service.dispatch

            check(
                Path(service.dispatch.__file__).resolve().parent.parent == WINTER,
                "Используйте Winter/run",
            )
            d.open_stand()
        stack.callback(d.shutdown)
        team = f"http://127.0.0.1:{a.port + (a.mode != 'demo')}/team/"
        print(addr + "admin/", team, a.mode, d.revision, flush=True)
        for part in guests:
            threading.Thread(target=part.serve_forever, daemon=True).start()
        if a.team_lan:
            print(f"https://{a.team_lan.ip}:{a.port + 1}/team/", flush=True)
        if a.open:
            webbrowser.open(addr + "admin/")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
            for part in guests:
                part.shutdown()


if __name__ == "__main__":
    main()
