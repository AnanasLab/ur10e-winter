"""WinterDesk. All queue transitions are serialized and durably committed here."""

import copy
import io
import json
import secrets
import shutil
import sqlite3
import threading
import time
import zipfile
from pathlib import Path

from projects import CAMS, LOCK, sha, validate

BASE = Path(__file__).resolve().parent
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
    code = (BASE / "static/agent.py").read_bytes()
    meta = dict(
        format="winter-project-v2",
        task=task,
        team=team,
        entry="agent.py:run",
        mode="gym",
        lock=LOCK,
        resources=dict(profile="cpu-v1", memory_mib=3072),
        cameras=CAMS,
        files={"agent.py": sha(code)},
        weights=[],
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", 8) as z:
        for name, value in [
            ("agent.py", code),
            ("winter.json", json.dumps(meta).encode()),
        ]:
            z.writestr(zipfile.ZipInfo(name), value, compress_type=8)
    return buf.getvalue()


def points(task, b):
    count = number(b.get("count"), TASKS[task])
    extra = b.get("extra", False) is True
    if task == "tree" and extra:
        return 0
    return count + 3 * int(task == "ornaments" and extra)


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
    def __init__(self, path, mode="demo", winter=None):
        self.mode, self.winter, self.root = mode, winter, Path(path).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.devices = None
        self.signals = {}
        self.db = sqlite3.connect(self.root / "desk.sqlite", check_same_thread=False)
        self.db.execute(
            "create table if not exists event (id integer primary key, state text, mode text)"
        )
        row = self.db.execute("select state,mode from event where id=1").fetchone()
        if row:
            check(row[1] == mode, "Выберите отдельный каталог для этого режима")
            self.s = json.loads(row[0])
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
                (json.dumps(s, ensure_ascii=False), self.mode),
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
            note="",
        )
        s["runs"].append(r)
        if mode != "sim":
            s["queue"].append(r["id"])
        return r

    def view(self, actor):
        with self.lock:
            s = self.s
            out = {k: s[k] for k in ("rev", "settings", "queue", "paused")}
            admin = actor == "admin"
            out.update(
                actor=actor,
                mode=self.mode,
                now=time.time(),
                sim=bool(self.winter),
                projects=[p for p in s["projects"] if admin or actor == p["team"]],
                board=table(s) if admin or s["settings"]["publish"] else [],
                runs=[],
                teams=list(s["teams"]) if admin else [],
                audit=s["audit"][-120:] if admin else [],
                left={
                    t: {m: max(0, quota(s, actor, t, m)) for m in STAGES} for t in TASKS
                },
            )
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
                                "ended",
                            )
                            if k in r
                        }
                    )
            out = copy.deepcopy(out)
        out["free"] = round(shutil.disk_usage(self.root).free / 2**30, 1)
        if self.devices:
            out["feed"] = self.devices.info()
        return out

    def action(self, actor, b, blob=None):
        with self.lock:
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
                recent = [
                    row
                    for row in s["audit"][b.get("rev", 0) :]
                    if row["action"] == "settings"
                    or (
                        op != "settings"
                        and (row["id"] == i or row["action"] == "pause")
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
            if op == "team":
                name = clean(b["name"], 48)
                check(
                    name.casefold() not in ("admin", "system")
                    and name.casefold() not in [x.casefold() for x in s["teams"]],
                    "Имя уже занято",
                )
                token = secrets.token_urlsafe(18)
                s["teams"][name] = sha(token.encode())
                reply = dict(team=name, code=token)
                info = name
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
                s["paused"] = not s["paused"]
                info = s["paused"]
            elif op == "add":
                check(not admin)
                p = self.add(s, actor, b["task"], blob)
                reply = {"project": p["id"]}
                info = p["digest"][:12]
            elif op == "join":
                check(not admin)
                pid = number(b["pid"], len(s["projects"]))
                check(pid > 0)
                p = s["projects"][pid - 1]
                check(
                    p["team"] == actor and p["task"] in cfg["tasks"],
                    "Задача недоступна",
                )
                mode = b["mode"]
                check(mode in ["sim", *STAGES])
                if mode != "sim":
                    check(self.mode != "sim", "Работает только симулятор")
                if mode == "sim":
                    check(self.winter or self.mode == "demo", "Isaac Sim не подключён")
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
                    check(quota(s, actor, p["task"], mode) > 0, "Квота исчерпана")
                    check(
                        not any(
                            x["team"] == actor
                            and x["mode"] != "sim"
                            and x["status"] in OPEN
                            for x in s["runs"]
                        ),
                        "У команды уже есть активная заявка на стенд",
                    )
                r = self.new(s, p, mode, number(b.get("seed", 0), 2147483647))
                i = r["id"]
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
                    check(self.mode == "demo" or self.devices, "Стенд не подключён")
                    check(
                        b.get("clear") is True and b.get("scene") is True,
                        "Проверьте сцену и путь до HOME",
                    )
                    if self.mode != "demo":
                        check(self.devices.info()["ready"], "Нет готовности стенда")
                        check(
                            b.get("confirm") == "UR10e " + p["digest"][:12],
                            "Подтверждение не совпало",
                        )
                    r.update(status="running", authorized=time.time())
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
                    info = clean(b["note"])
                    r.update(status="void", note=info)
                    if op == "retry":
                        rep = self.new(s, p, r["mode"])
                        rep["retryOf"] = i
                        q.insert(0, q.pop())
                else:
                    raise Problem("Неизвестная операция")
            self.commit(s, actor, op, i, info)
            if stop:
                stop.set()
            if launch:
                signal = self.signals[i] = threading.Event()
                threading.Thread(
                    target=self.worker, args=(*launch, signal), daemon=False
                ).start()
            return dict(**reply, id=i, rev=s["rev"])

    def worker(self, r, p, signal):
        from runner import execute

        idx = r["id"]
        sim = r["mode"] == "sim"

        def started():
            with self.lock:
                s = copy.deepcopy(self.s)
                s["runs"][idx - 1]["start"] = time.time()
                self.commit(s, "system", "clock", idx)

        try:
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
