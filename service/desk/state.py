"""WinterDesk. All queue transitions are serialized and durably committed here."""

import copy
import io
import json
import shutil
import sqlite3
import subprocess
import threading
import time
import zipfile
from pathlib import Path

from .access import Access
from service.projects import CAMS, project_bytes, sha, validate

BASE = Path(__file__).resolve().parent
WINTER = BASE.parents[1]
SPEC = json.loads((WINTER / "sdk/spec.json").read_text())
LIMIT_S = SPEC["clock"]["limit_s"]
TASKS = {"tree": 7, "ornaments": 10, "snowmen": 5}
VIEWS = ["left", "right", "wrist", "shoulder_down", "shoulder_up"]
STAGES = ["practice", "ranked"]
OPEN = ("queued", "held", "ready", "running", "stopping", "review")
OCCUPIED = ("ready", "running", "stopping", "review")


class Problem(Exception):
    pass


def check(ok, msg="Действие недоступно. Обновите страницу."):
    if not ok:
        raise Problem(msg)


def number(v, hi):
    check(
        type(v) is int and 0 <= v <= hi, "Проверьте число. Допустимо от 0 до " + str(hi)
    )
    return v


def clean(v, n=400):
    check(
        isinstance(v, str) and len(v) <= n and v.strip() and v.strip().isprintable(),
        "Проверьте текстовое поле",
    )
    return v.strip()


def sample(team, task):
    return project_bytes(
        WINTER / "examples/gym", task, team, "agent.py:run", "gym", CAMS
    )


def kit():
    """Package the current public files only. Do not copy the checkout or runtime data."""
    files = [
        "service/__init__.py",
        "service/projects.py",
        "examples/gym/agent.py",
        "sdk/spec.json",
        "PLATFORM.md",
    ]
    files += [f"scene/winter/{name}.npz" for name in SPEC["variable"]["snow_meshes"]]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name in files:
            archive.writestr(
                zipfile.ZipInfo(name), (WINTER / name).read_bytes(), compress_type=8
            )
    return buf.getvalue()


def revision():
    try:
        if (WINTER / ".git").exists():
            return subprocess.check_output(
                ["git", "rev-parse", "--short=12", "HEAD"], cwd=WINTER, text=True
            ).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return sha((WINTER / "winter.sha256").read_bytes())[:12]


def points(task, b):
    count = number(b.get("count"), TASKS[task])
    extra = b.get("extra", False) is True
    if task == "tree" and extra:
        return 0
    if task == "ornaments":
        return count * SPEC["rules"]["ball_points"] + SPEC["rules"][
            "star_points"
        ] * int(extra)
    return count


def initial(demo):
    return dict(
        rev=0,
        teams={},
        projects=[],
        runs=[],
        queue=[],
        audit=[],
        paused=False,
        settings=dict(
            practice=5 if demo else 0,
            ranked=3 if demo else 0,
            phase="both" if demo else "closed",
            tasks=list(TASKS),
            publish=demo,
            formula="best",
        ),
    )


def quota(s, team, task, mode):
    return s["settings"][mode] - sum(
        1
        for r in s["runs"]
        if r["team"] == team
        and r["task"] == task
        and r["mode"] == mode
        and r["status"] in (*OPEN, "done")
    )


def table(s):
    board = []
    for team in s["teams"]:
        cells = {}
        for task in TASKS:
            scores = [
                r["score"]
                for r in s["runs"]
                if r["team"] == team
                and r["task"] == task
                and r["mode"] == "ranked"
                and r["status"] == "done"
            ]
            if scores:
                cells[task] = (
                    max(scores) if s["settings"]["formula"] == "best" else sum(scores)
                )
        if cells:
            board.append(dict(team=team, cells=cells, total=sum(cells.values())))
    return sorted(board, key=lambda row: -row["total"])


class Desk:
    def __init__(self, path, mode="demo"):
        check(mode in ("stand", "sim", "demo"))
        self.mode, self.root = mode, Path(path).resolve()
        self.storage_mode = "demo" if mode == "demo" else "shared"
        self.revision = revision()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.devices = None
        self.signals = {}
        self.stand_idle = threading.Condition(self.lock)
        self.switching = None
        self.stand_error = ""
        self.closing = False
        self.db = sqlite3.connect(self.root / "desk.sqlite", check_same_thread=False)
        self.db.execute(
            "create table if not exists event (id integer primary key, state text, mode text)"
        )
        self.access = Access(self)
        self.team_url = None
        row = self.db.execute("select state,mode from event where id=1").fetchone()
        if row:
            if row[1] != self.storage_mode and not (
                self.storage_mode == "shared" and row[1] in ("sim", "stand")
            ):
                self.db.close()
                raise Problem(
                    "Демонстрационные и рабочие данные должны храниться отдельно"
                )
            self.s = json.loads(row[0])
            if self.mode == "stand" and self.s.get("standOffline"):
                self.s["paused"] = True
            for r in self.s["runs"]:
                if r["status"] in ("running", "stopping", "ready"):
                    if r["mode"] == "sim":
                        r.update(status="failed", note="Перезапуск сервера")
                    elif r["status"] == "ready":
                        r.update(status="queued")
                        self.s["queue"].insert(0, r["id"])
                    else:
                        r.update(
                            status="review",
                            note="Связь прервалась. Проверьте стенд и результат.",
                        )
                        self.s["paused"] = True
            self.commit(self.s, "system", "restart")
        else:
            self.s = initial(mode == "demo")
            if mode == "demo":
                self.seed()
            self.commit(self.s, "system", "create")

    def commit(self, s, actor, action, idx=None, details=None):
        s["rev"] += 1
        s["audit"].append(
            dict(at=time.time(), actor=actor, action=action, id=idx, details=details)
        )
        with self.db:
            self.db.execute(
                "insert or replace into event values (1,?,?)",
                (json.dumps(s, ensure_ascii=False), self.storage_mode),
            )
        self.s = s

    def seed(self):
        s = self.s
        for t, task in zip(
            ["Полюс", "Квант", "Орбита", "Вектор", "Спектр", "Импульс"],
            ["ornaments", "snowmen", "tree", "ornaments", "tree", "snowmen"],
        ):
            s["teams"][t] = ""
            self.add(s, t, task, sample(t, task))
        for i, k in [(1, 3), (2, 2), (3, 4)]:
            r = self.new(s, s["projects"][i - 1], "ranked")
            r.update(
                status="done",
                score=k,
                count=k,
                extra=False,
                ended=time.time() - 3600,
                created=time.time() - 3900,
            )
            s["queue"].pop()
        for i in [2, 3, 4, 5, 6]:
            self.new(
                s, s["projects"][i - 1], "practice" if i in (3, 4, 6) else "ranked"
            )

    def add(self, s, team, task, blob):
        try:
            meta = validate(blob)
        except Exception as e:
            raise Problem("ZIP не прошёл проверку Winter. " + str(e)[:140]) from e
        check(
            meta["team"] == team,
            "В winter.json должно быть имя вашей команды — " + team,
        )
        check(
            meta["task"] == task and task in TASKS,
            "Задача внутри ZIP отличается от выбранной",
        )
        digest = sha(blob)
        for p in s["projects"]:
            if p["digest"] == digest:
                return p
        target = self.root / (digest + ".zip")
        temp = target.with_suffix(".tmp")
        temp.write_bytes(blob)
        temp.replace(target)
        p = dict(
            id=len(s["projects"]) + 1,
            team=team,
            task=task,
            digest=digest,
            created=time.time(),
            entry=meta["entry"],
            cameras=meta["cameras"],
            api=meta["mode"],
            size=len(blob),
            v=1 + sum(x["team"] == team and x["task"] == task for x in s["projects"]),
        )
        s["projects"].append(p)
        return p

    def new(self, s, p, mode, seed=0):
        r = dict(
            id=len(s["runs"]) + 1,
            pid=p["id"],
            team=p["team"],
            v=p["v"],
            task=p["task"],
            mode=mode,
            status="queued",
            created=time.time(),
            seed=seed,
            revision=self.revision,
            note="",
        )
        s["runs"].append(r)
        if mode != "sim":
            s["queue"].append(r["id"])
        return r

    def verify_sim(self, s, p, source, digest):
        """Check the selected run and the actual bytes even for pre-migration runs."""
        check(number(source, len(s["runs"])) > 0)
        origin = s["runs"][source - 1]
        check(
            origin["mode"] == "sim"
            and origin["status"] == "done"
            and origin["pid"] == p["id"]
            and origin["team"] == p["team"]
            and origin["task"] == p["task"]
            and digest == p["digest"],
            "Выберите завершённую симуляцию этой версии.",
        )
        if self.mode == "demo":
            return
        try:
            report = json.loads((self.root / str(source) / "summary.json").read_text())
            blob = (self.root / (p["digest"] + ".zip")).read_bytes()
        except (OSError, ValueError) as exc:
            raise Problem("Нет исходного ZIP или отчёта симуляции.") from exc
        check(
            isinstance(report, dict)
            and report.get("backend") == "isaac"
            and report.get("team") == p["team"]
            and report.get("task") == p["task"]
            and report.get("sha256") == digest == sha(blob),
            "ZIP не совпадает с отчётом Isaac Sim.",
        )

    def view(self, actor):
        with self.lock:
            s = self.s
            out = {k: s[k] for k in ("rev", "settings", "queue", "paused")}
            admin = actor == "admin"
            out.update(
                actor=actor,
                mode=self.mode,
                now=time.time(),
                sim=self.mode != "demo",
                simBusy=any(
                    r["mode"] == "sim" and r["status"] in OPEN for r in s["runs"]
                ),
                revision=self.revision,
                limit_s=LIMIT_S,
                counts=TASKS,
                rules=SPEC["rules"],
                projects=[p for p in s["projects"] if admin or actor == p["team"]],
                board=table(s) if admin or s["settings"]["publish"] else [],
                runs=[],
                teams=list(s["teams"]) if admin else [],
                audit=s["audit"][-120:] if admin else [],
                left={
                    t: {m: max(0, quota(s, actor, t, m)) for m in STAGES} for t in TASKS
                },
            )
            if admin:
                out.update(rosterVersion=s.get("rosterVersion", 0),
                           passwordSet=bool(self.access.password()), teamURL=self.team_url)
            for r in s["runs"]:
                if admin or actor == r["team"]:
                    out["runs"].append(r)
                elif r["mode"] != "sim" and (
                    r["status"] in OPEN
                    or (
                        r["mode"] == "ranked"
                        and r["status"] == "done"
                        and s["settings"]["publish"]
                    )
                ):
                    out["runs"].append(
                        {
                            k: r[k]
                            for k in (
                                "id",
                                "team",
                                "task",
                                "mode",
                                "status",
                                "created",
                                "start",
                                "score",
                                "revision",
                                "ended",
                            )
                            if k in r
                        }
                    )
            devices = None if self.switching else self.devices
            if admin and self.mode == "stand":
                out["stand"] = self.switching or ("connected" if devices else "disconnected")
                out["standError"] = self.stand_error
            out = copy.deepcopy(out)
        out["free"] = round(shutil.disk_usage(self.root).free / 2**30, 1)
        if devices:
            out["feed"] = devices.info() if admin else devices.pictures.links()
        return out

    def open_stand(self):
        if self.s.get("standOffline"):
            return
        from .runner import Devices
        try:
            self.devices = Devices.open(self.root)
        except Exception as exc:
            # Keep the operator page available to retry a busy station.
            self.stand_error = str(exc)[:240] or type(exc).__name__
            s = copy.deepcopy(self.s)
            s["paused"] = s["standOffline"] = True
            self.commit(s, "system", "standError", details=self.stand_error)

    def switch_stand(self, connect):
        """Only the observer owns the station lock. Wait for the real worker first."""
        from .runner import Devices

        error = ""
        devices = None
        try:
            if connect:
                devices = Devices.open(self.root)
            else:
                with self.stand_idle:
                    self.stand_idle.wait_for(lambda: all(
                        self.s["runs"][i-1]["mode"] == "sim" for i in self.signals
                    ))
                    old, self.devices = self.devices, None
                old.close()
        except Exception as exc:
            error = str(exc)[:240] or type(exc).__name__
        with self.stand_idle:
            self.devices = devices
            self.stand_error = error
            self.switching = None
            self.stand_idle.notify_all()
            s = copy.deepcopy(self.s)
            s["standOffline"] = devices is None
            event = "standError" if error else "connected" if connect else "disconnected"
            self.commit(s, "system", event, details=error or None)

    def shutdown(self):
        with self.stand_idle:
            self.closing = True
            for signal in self.signals.values():
                signal.set()
            self.stand_idle.wait_for(lambda: not self.signals and not self.switching)
            devices, self.devices = self.devices, None
        if devices:
            devices.close()

    def action(self, actor, b, blob=None):
        with self.lock:
            check(not self.closing, "Сервер завершает работу")
            s = copy.deepcopy(self.s)
            cfg, q = s["settings"], s["queue"]
            op = b["op"]
            i = b.get("id")
            admin = actor == "admin"
            check(admin or actor in s["teams"], "Нет доступа")
            check(type(i) is int or i is None, "Неверный номер заявки")
            if op not in ("add", "join", "cancel", "stop"):
                check(admin, "Только оператор")
            if op in ("settings", "score", "start", "retry", "void"):
                # Unrelated submissions must not invalidate an open judging form.
                number(b.get("rev"), s["rev"])
                recent = [
                    row
                    for row in s["audit"][b.get("rev", 0) :]
                    if row["action"] == "settings"
                    or (
                        op != "settings"
                        and (row["id"] == i or row["action"] in ("pause", "disconnect", "connect"))
                    )
                ]
                check(not recent, "Данные заявки изменились. Откройте её заново.")
            elif op in (
                "sort",
                "up",
                "down",
                "last",
                "first",
                "pick",
                "pause",
                "disconnect",
                "connect",
                "release",
                "hold",
                "restore",
            ):
                check(
                    s["rev"] == b.get("rev"),
                    "Состояние изменилось. Проверьте данные и повторите действие.",
                )
            reply = {}
            info = None
            launch = None
            stop = None
            from . import roster
            if op in ("disconnect", "connect"):
                check(self.mode == "stand" and not self.switching, "Стенд недоступен")
                connect = op == "connect"
                check(connect == (self.devices is None), "Состояние стенда изменилось")
                s["paused"] = s["standOffline"] = True
                i = None
                for r in s["runs"]:
                    if r["mode"] == "sim":
                        continue
                    if r["status"] == "ready":
                        r["status"] = "queued"
                        q.insert(0, r["id"])
                    elif r["status"] in ("running", "stopping"):
                        check(not connect, "Попытка ещё не завершена")
                        i = r["id"]
                        r["status"] = "stopping"
                        stop = self.signals[i]
            elif op == "team":
                name = roster.team_name(s, b["name"], new=True)
                check(len(s["teams"]) < 300, "Слишком много команд")
                reply = dict(team=name, code=self.access.issue(s, name))
                s["rosterVersion"] = s.get("rosterVersion", 0) + 1
                info = name
            elif op in roster.OPS:
                result = roster.apply(self, s, b)
                info = b["team"] if op == "rotate" else dict(
                    teams=len(result["added"]), members=len(result["changes"]))
            elif op == "preview":
                check(b["plan"]["op"] in ("importCSV", "distribute"))
                return roster.apply(self, s, b["plan"])
            elif op == "settings":
                check(
                    b["phase"] in [*STAGES, "both", "closed"]
                    and b["formula"] in ["best", "sum"]
                )
                check(isinstance(b["tasks"], list) and set(b["tasks"]) <= set(TASKS))
                cfg.update(
                    phase=b["phase"],
                    tasks=b["tasks"],
                    formula=b["formula"],
                    publish=b["publish"] is True,
                    practice=number(b["practice"], 999),
                    ranked=number(b["ranked"], 999),
                )
                info = cfg.copy()
            elif op == "pause":
                check(not s.get("standOffline") or self.mode != "stand", "Сначала подключите стенд")
                s["paused"] = not s["paused"]
                info = s["paused"]
            elif op == "add":
                check(not admin)
                p = self.add(s, actor, b["task"], blob)
                reply = {"project": p["id"]}
                info = p["digest"][:12]
            elif op == "join":
                pid = number(b["pid"], len(s["projects"]))
                check(pid > 0)
                p = s["projects"][pid - 1]
                check(
                    (admin or p["team"] == actor) and p["task"] in cfg["tasks"],
                    "Задача недоступна",
                )
                mode = b["mode"]
                check(mode in ["sim", *STAGES])
                source = b.get("sourceSim")
                if mode == "sim":
                    check(not admin and source is None)
                    check(
                        not any(
                            x["mode"] == "sim" and x["status"] in OPEN
                            for x in s["runs"]
                        ),
                        "Симулятор занят",
                    )
                else:
                    check(
                        cfg["phase"] in ("both", mode),
                        "Приём заявок на этот этап закрыт",
                    )
                    check(quota(s, p["team"], p["task"], mode) > 0, "Квота исчерпана")
                    check(
                        not any(
                            x["team"] == p["team"]
                            and x["mode"] != "sim"
                            and x["status"] in OPEN
                            for x in s["runs"]
                        ),
                        "У команды уже есть активная заявка на стенд",
                    )
                    if admin or self.mode == "sim" or source is not None:
                        check(
                            source is not None,
                            "Выберите завершённую попытку Isaac Sim.",
                        )
                        self.verify_sim(s, p, source, b.get("digest"))
                r = self.new(s, p, mode, number(b.get("seed", 0), 2147483647))
                i = r["id"]
                if source is not None:
                    r.update(sourceSim=source, digest=p["digest"], requestedBy=actor)
                    info = dict(team=p["team"], sourceSim=source, digest=p["digest"])
                if mode == "sim":
                    r.update(status="running", start=time.time())
                    launch = (r, p)
            elif op == "sort":
                q.sort(key=lambda idx: list(TASKS).index(s["runs"][idx - 1]["task"]))
            else:
                check(number(i, len(s["runs"])) > 0)
                r = s["runs"][i - 1]
                p = s["projects"][r["pid"] - 1]
                status = r["status"]
                check(admin or r["team"] == actor, "Нет доступа")
                if op in ("pick", "up", "down", "last", "first", "hold"):
                    check(status == "queued" and i in q)
                    pos = q.index(i)
                    q.remove(i)
                    if op == "pick":
                        check(self.mode != "sim", "Для вызова подключите стенд.")
                        check(not s["paused"], "Очередь на паузе")
                        check(
                            not any(
                                x["status"] in OCCUPIED and x["mode"] != "sim"
                                for x in s["runs"]
                            ),
                            "Завершите текущую заявку",
                        )
                        r.update(status="ready")
                    elif op == "hold":
                        r.update(status="held")
                    elif op == "last":
                        q.append(i)
                    elif op == "first":
                        q.insert(0, i)
                    else:
                        q.insert(max(0, pos + (1 if op == "down" else -1)), i)
                elif op in ("release", "restore"):
                    check(status == ("ready" if op == "release" else "held"))
                    r.update(status="queued")
                    q.insert(0 if op == "release" else len(q), i)
                elif op == "cancel":
                    check(status in ("queued", "held"))
                    if i in q:
                        q.remove(i)
                    r.update(status="cancelled", ended=time.time())
                elif op == "start":
                    check(
                        status == "ready"
                        and not s["paused"]
                        and b.get("digest") == p["digest"]
                    )
                    check(r["task"] in cfg["tasks"], "Задача отключена")
                    check(
                        self.mode == "demo" or (self.mode == "stand" and self.devices),
                        "Стенд не подключён",
                    )
                    if "sourceSim" in r:
                        self.verify_sim(s, p, r["sourceSim"], r["digest"])
                    check(
                        b.get("clear") is True and b.get("scene") is True,
                        "Проверьте сцену и путь до HOME",
                    )
                    if self.mode != "demo":
                        feed = self.devices.info()
                        check(feed["ready"], "Нет готовности стенда")
                        if b.get("resumeIdle") is True:
                            check(feed["home"], "После прерывания захвата требуется HOME")
                            r["resumeIdle"] = True
                        check(
                            b.get("confirm") == "UR10e " + p["digest"][:12],
                            "Подтверждение не совпало",
                        )
                    r.update(
                        status="running", authorized=time.time(), revision=self.revision
                    )
                    launch = (r, p)
                elif op == "stop":
                    check(status == "running" and (admin or r["mode"] == "sim"))
                    r.update(status="stopping")
                    stop = self.signals[i]
                elif op == "score":
                    check(r["mode"] != "sim" and status in ("review", "done"))
                    note = b.get("note", "").strip()
                    if status == "done":
                        check(note, "Укажите причину исправления")
                    info = dict(
                        old=r.get("score"),
                        new=points(r["task"], b),
                        note=clean(note) if note else "",
                    )
                    if r["task"] == "snowmen":
                        r["aligned"] = number(b.get("aligned", 0), b["count"])
                    r.update(
                        status="done",
                        score=info["new"],
                        count=b["count"],
                        extra=b.get("extra") is True,
                        note=info["note"],
                    )
                elif op in ("retry", "void"):
                    check(status == "review" and r["mode"] != "sim")
                    note = b.get("note")
                    info = clean(note) if note else (r.get("error") or "Технический сбой")
                    r.update(status="void", note=info)
                    if op == "retry":
                        rep = self.new(s, p, r["mode"])
                        rep["retryOf"] = i
                        if "sourceSim" in r:
                            rep.update(
                                sourceSim=r["sourceSim"],
                                digest=r["digest"],
                                requestedBy=actor,
                            )
                        q.insert(0, q.pop())
                else:
                    raise Problem("Неизвестная операция")
            self.commit(s, actor, op, i, info)
            if stop:
                stop.set()
            if op in ("connect", "disconnect"):
                self.switching = "connecting" if connect else "disconnecting"
                self.stand_error = ""
                threading.Thread(target=self.switch_stand, args=(connect,), daemon=False).start()
            if launch:
                signal = self.signals[i] = threading.Event()
                threading.Thread(
                    target=self.worker, args=(*launch, signal), daemon=False
                ).start()
            return dict(**reply, id=i, rev=s["rev"])

    def worker(self, r, p, signal):

        idx = r["id"]
        sim = r["mode"] == "sim"

        def started():
            with self.lock:
                s = copy.deepcopy(self.s)
                s["runs"][idx - 1]["start"] = time.time()
                self.commit(s, "system", "clock", idx)

        try:
            from service.desk.runner import execute

            result = execute(self, r, p, signal, started)
            if sim:
                result.update(status="done" if not signal.is_set() else "cancelled")
        except Exception as exc:
            result = dict(
                status="cancelled" if signal.is_set() else "failed",
                error=str(exc)[:500],
            )
        with self.lock:
            s = copy.deepcopy(self.s)
            item = s["runs"][idx - 1]
            if not sim:
                result["status"] = "review"
                if result.get("error") and self.mode == "stand":
                    s["paused"] = True
            item.update(ended=time.time(), **result)
            self.commit(s, "system", "finish", idx, result.get("error"))
            self.signals.pop(idx, None)
            self.stand_idle.notify_all()
