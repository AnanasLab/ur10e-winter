"""Private invitation material and logins. No credentials in event views or audit."""
import hashlib
import hmac
import os
import secrets
import threading
import time
from collections import defaultdict, deque

from service.projects import sha

ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
REMEMBER = 30 * 86400


def short_code():
    return "-".join("".join(secrets.choice(ALPHABET) for _ in range(4)) for _ in range(2))


def password_hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=3,
                          maxmem=64 * 1024**2, dklen=32)


class Access:
    def __init__(self, desk):
        self.desk = desk
        self.failures = defaultdict(deque)
        self.login_lock = threading.Lock()
        path = desk.root / "invitations.key"
        if not path.exists():
            with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as f:
                f.write(secrets.token_bytes(32))
        self.key = path.read_bytes()
        if len(self.key) != 32:
            raise ValueError("Invalid invitations.key")
        with desk.db:
            desk.db.execute("CREATE TABLE IF NOT EXISTS operator_password "
                            "(id INTEGER PRIMARY KEY, salt BLOB, digest BLOB)")
            desk.db.execute("CREATE TABLE IF NOT EXISTS operator_sessions "
                            "(digest TEXT PRIMARY KEY, expiry REAL)")
            desk.db.execute("DELETE FROM operator_sessions WHERE expiry <= ?", (time.time(),))

    def _code(self, nonce):
        raw = hmac.digest(self.key, nonce.encode(), "sha256")
        code = "".join(ALPHABET[b % len(ALPHABET)] for b in raw[:8])
        code = code[:4] + "-" + code[4:]
        return code

    def invitation(self, state, name):
        nonce = state.get("invitations", {}).get(name)
        if not nonce:
            return None
        code = self._code(nonce)
        return code if sha(code.encode()) == state["teams"][name] else None

    def issue(self, state, name):
        used = set(state["teams"].values())
        while True:
            nonce = secrets.token_hex(16)
            code = self._code(nonce)
            digest = sha(code.encode())
            if digest not in used:
                state.setdefault("invitations", {})[name] = nonce
                state["teams"][name] = digest
                return code

    def password(self):
        with self.desk.lock:
            return self.desk.db.execute(
                "SELECT salt,digest FROM operator_password WHERE id=1").fetchone()

    def operator_ok(self, secret, code):
        saved = self.password()
        if saved:
            salt, digest = saved
            return hmac.compare_digest(password_hash(code, salt), digest)
        if len(secret) == 9:
            code = code.strip().upper().replace("-", "")
            secret = secret.replace("-", "")
        return bool(secret) and hmac.compare_digest(code.encode(), secret.encode())

    def authenticate(self, srv, role, ip, fields, change=False):
        from .state import check
        with self.login_lock:
            now = time.monotonic()
            key = role, ip
            failures = self.failures[key]
            while failures and failures[0] <= now - 60:
                failures.popleft()
            check(len(failures) < 6, "Слишком много попыток. Подождите минуту.")
            code = fields["code"]
            check(isinstance(code, str) and 0 < len(code) <= 256, "Введите пароль или код")
            actor = None
            if role == "admin":
                if self.operator_ok(srv.secret, code):
                    actor = "admin"
            else:
                code = code.strip()
                compact = "".join(code.upper().split()).replace("-", "")
                if len(compact) == 8:
                    code = compact[:4] + "-" + compact[4:]
                digest = sha(code.encode())
                with self.desk.lock:
                    actor = next((name for name, value in self.desk.s["teams"].items()
                                  if value and hmac.compare_digest(value, digest)), None)
            if not actor:
                failures.append(now)
            check(actor, "Неверный пароль или код доступа")
            self.failures.pop(key, None)
            if change:
                new = fields["password"]
                check(role == "admin" and isinstance(new, str) and 8 <= len(new) <= 128
                      and new.isprintable() and new.strip() and new != code,
                      "Нужен новый пароль длиной от 8 до 128 символов")
                salt = secrets.token_bytes(16)
                hashed = password_hash(new, salt)
            with self.desk.lock:
                db = self.desk.db
                if change:
                    with db:
                        db.execute("INSERT OR REPLACE INTO operator_password VALUES (1,?,?)",
                                   (salt, hashed))
                        db.execute("DELETE FROM operator_sessions")
                    srv.sessions.clear()
                sid = secrets.token_urlsafe(32)
                remember = actor == "admin" and fields.get("remember") is True and self.password()
                lifetime = REMEMBER if remember else 43200
                stamp = time.time()
                if remember:
                    with db:
                        db.execute("DELETE FROM operator_sessions WHERE expiry <= ?", (stamp,))
                        db.execute("INSERT INTO operator_sessions VALUES (?,?)",
                                   (sha(sid.encode()), stamp + lifetime))
                else:
                    srv.sessions = {k:v for k,v in srv.sessions.items() if v[1] > stamp}
                    srv.sessions[sid] = (actor, stamp + lifetime,
                                         None if actor == "admin" else digest)
                return sid, bool(remember)

    def identify(self, srv, role, sid):
        with self.desk.lock:
            if self.desk.mode == "demo":
                return "admin" if role == "admin" else "Полюс"
            if not sid:
                return None
            actor, expiry, version = srv.sessions.get(sid, (None, 0, None))
            if role == "admin" and actor is None:
                saved = self.desk.db.execute(
                    "SELECT 1 FROM operator_sessions WHERE digest=? AND expiry>?",
                    (sha(sid.encode()), time.time())).fetchone()
                return "admin" if saved else None
            if expiry <= time.time() or (actor == "admin") != (role == "admin"):
                return None
            if role == "team" and version != self.desk.s["teams"].get(actor):
                return None
            return actor

    def logout(self, srv, sid):
        with self.desk.lock, self.desk.db:
            srv.sessions.pop(sid, None)
            if srv.admin:
                self.desk.db.execute("DELETE FROM operator_sessions WHERE digest=?",
                                     (sha(sid.encode()),))
