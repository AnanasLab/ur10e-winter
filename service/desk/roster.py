"""On-site registration. Apply to a private state copy, then commit once."""
import csv
import io
import random
import secrets
from collections import Counter

from .state import Problem, check, clean, number

OPS = {"register", "removeMember", "importCSV", "distribute", "rotate"}
LIMIT = 1500


def team_name(state, raw, *, new=False):
    name = clean(raw, 48)
    existing = next((t for t in state["teams"] if t.casefold() == name.casefold()), None)
    check(name.casefold() not in ("admin", "system") and not (new and existing), "Имя уже занято")
    return existing or name


def rows_csv(text):
    check(isinstance(text, str), "Нужен CSV в UTF-8")
    text = text.lstrip("\ufeff").strip()
    check(text, "Список пуст")
    header = text.splitlines()[0]
    separator = max((",", ";", "\t"), key=header.count)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=separator, strict=True)
    titles = {"имя": "name", "фио": "name", "name": "name",
              "участник": "name", "команда": "team", "team": "team",
              "контакт": "contact", "contact": "contact", "telegram": "contact",
              "email": "contact"}
    try:
        cols = [titles.get(k.strip().casefold()) for k in next(reader)]
        check(None not in cols and len(set(cols)) == len(cols)
              and ("name" in cols or "team" in cols),
              "Заголовок CSV должен содержать Имя, Контакт или Команда. Пример есть в шаблоне.")
        for row in reader:
            if not any(x.strip() for x in row):
                continue
            check(len(row) == len(cols), f"Строка {reader.line_num} · проверьте число столбцов")
            yield reader.line_num, dict(zip(cols, (x.strip() for x in row)))
    except csv.Error as e:
        raise Problem(f"Строка {reader.line_num} · проверьте кавычки и разделитель") from e


def apply(desk, s, b):
    check(b.get("version") == s.get("rosterVersion", 0),
          "Состав изменился. Обновите список и повторите действие.")
    members = s.setdefault("members", [])
    op = b["op"]
    added = []
    changes = []
    skipped = 0

    def ensure(raw):
        name = team_name(s, raw)
        if name not in s["teams"]:
            check(len(s["teams"]) < 300, "Слишком много команд")
            desk.access.issue(s, name)
            added.append(name)
        return name

    def register(row, current=None, line=None):
        nonlocal skipped
        name = clean(row["name"], 96)
        contact = clean(row["contact"], 120) if row.get("contact") else ""
        team = ensure(row["team"]) if row.get("team") else ""
        for other in members:
            if other is current:
                continue
            same_contact = contact and other["contact"].casefold() == contact.casefold()
            same_name = other["name"].casefold() == name.casefold()
            if same_contact or same_name and not (contact and other["contact"]):
                if line and (other["name"], other["contact"], other["team"]) == (name, contact, team):
                    skipped += 1
                    return
                raise Problem("Запись уже есть. Уточните имя или укажите разные контакты для тёзок.")
        if current is None:
            check(len(members) < LIMIT, f"Допустимо до {LIMIT} участников")
            current = {"key": secrets.token_hex(8)}
            members.append(current)
        current.update(name=name, contact=contact, team=team)
        changes.append(current)

    if op in ("register", "removeMember"):
        key = b.get("key")
        current = next((m for m in members if m["key"] == key), None)
        check(current or (op == "register" and not key), "Участник не найден")
        if op == "removeMember":
            members.remove(current)
        else:
            check(not b.get("team") or b["team"] in s["teams"], "Проверьте команду")
            register(b, current)
    elif op == "rotate":
        check(b["team"] in s["teams"], "Команда не найдена")
        desk.access.issue(s, b["team"])
    elif op == "importCSV":
        lines = 0
        for line, row in rows_csv(b["csv"]):
            lines += 1
            try:
                if row.get("name"):
                    register(row, line=line)
                else:
                    check(row.get("team") and not row.get("contact"), "Пропущено имя")
                    ensure(row["team"])
            except Problem as e:
                raise Problem(f"Строка {line} · {e}") from e
        check(lines, "В файле нет записей")
    elif op == "distribute":
        targets = b["targets"]
        check(isinstance(targets, list) and all(t in s["teams"] for t in targets)
              and len(targets) == len(set(targets)), "Проверьте список команд")
        new = number(b["new"], 300)
        prefix = clean(b["prefix"], 40) if new else ""
        targets = targets.copy()
        index = 1
        for _ in range(new):
            while team_name(s, f"{prefix} {index}") in s["teams"]:
                index += 1
            targets.append(ensure(f"{prefix} {index}"))
        check(targets, "Выберите команды или создайте новые")
        pool = [m for m in members if not m["team"] or
                (b.get("reshuffle") is True and m["team"] in targets)]
        check(pool and len(pool) >= new, "Не хватает свободных участников для новых команд")
        counts = Counter(m["team"] for m in members if m["team"] and not b.get("reshuffle"))
        rng = random.Random(clean(b["seed"], 64))
        rng.shuffle(pool)
        rng.shuffle(targets)
        for m in pool:
            team = min(targets, key=lambda t: counts[t])
            counts[team] += 1
            m["team"] = team
            changes.append(m)
    else:
        raise Problem("Неизвестная операция")
    s["rosterVersion"] = s.get("rosterVersion", 0) + 1
    return dict(added=added, changes=changes, skipped=skipped)
