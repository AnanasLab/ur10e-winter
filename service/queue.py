"""Small FIFO submission queue for Winter simulation jobs.

The queue owns validated ZIPs in an inbox directory and runs at most two
isolated judges concurrently. It is SQLite-backed, lease-based, and does not
grant physical robot access.
"""
from __future__ import annotations
import argparse, contextlib, json, os, secrets, sqlite3, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import zipfile, zlib
from .inbox import PAGE, receive
from .projects import LIMIT

STATUSES = ("queued", "running", "succeeded", "failed", "canceled")
MAX_WORKERS = 2
HEARTBEAT_PERIOD = 1.0


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = threading.Lock()
        with self._connect() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS jobs (
              id TEXT PRIMARY KEY, digest TEXT NOT NULL UNIQUE, team TEXT NOT NULL,
              task TEXT NOT NULL, mode TEXT NOT NULL, project TEXT NOT NULL,
              output TEXT NOT NULL, seeds TEXT NOT NULL, limit_s REAL NOT NULL,
              status TEXT NOT NULL, submitted REAL NOT NULL, started REAL,
              finished REAL, worker TEXT, lease TEXT, heartbeat REAL,
              deadline REAL, cancel_requested REAL, attempt INTEGER NOT NULL DEFAULT 0,
              error TEXT
            );
            CREATE INDEX IF NOT EXISTS jobs_status_order ON jobs(status, submitted, id);
            CREATE TABLE IF NOT EXISTS job_events (
              id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL,
              event TEXT NOT NULL, time REAL NOT NULL, detail TEXT
            );
            """)
            # Migrate databases created by the first queue implementation.
            columns = {r[1] for r in db.execute("PRAGMA table_info(jobs)")}
            additions = {
                'lease': 'TEXT', 'heartbeat': 'REAL', 'deadline': 'REAL',
                'cancel_requested': 'REAL', 'attempt': 'INTEGER NOT NULL DEFAULT 0',
            }
            for name, spec in additions.items():
                if name not in columns:
                    db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {spec}")
            rows = db.execute("SELECT id FROM jobs WHERE status='running'").fetchall()
            now = time.time()
            for (job_id,) in rows:
                db.execute("""UPDATE jobs SET status='queued', worker=NULL, lease=NULL,
                           heartbeat=NULL, deadline=NULL, cancel_requested=NULL,
                           error='service restarted before completion' WHERE id=?""", (job_id,))
                self._event(db, job_id, 'requeued_after_restart', 'previous lease was lost')

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _event(db, job_id, event, detail=None):
        db.execute("INSERT INTO job_events(job_id,event,time,detail) VALUES(?,?,?,?)",
                   (job_id, event, time.time(), detail))

    @staticmethod
    def _row(row):
        if row is None: return None
        out = dict(row)
        out['seeds'] = json.loads(out['seeds'])
        return out

    def add(self, *, digest, team, task, mode, project, output, seeds, limit_s):
        now = time.time(); job_id = secrets.token_urlsafe(12)
        with self.lock, self._connect() as db:
            try:
                db.execute("""INSERT INTO jobs
                  (id,digest,team,task,mode,project,output,seeds,limit_s,status,submitted,
                   started,finished,worker,lease,heartbeat,deadline,cancel_requested,attempt,error)
                  VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  (job_id, digest, team, task, mode, str(project), str(output),
                   json.dumps(list(seeds)), float(limit_s), 'queued', now,
                   None, None, None, None, None, None, None, 0, None))
                self._event(db, job_id, 'submitted')
                return self._row(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
            except sqlite3.IntegrityError:
                return self._row(db.execute("SELECT * FROM jobs WHERE digest=?", (digest,)).fetchone())

    def get(self, job_id):
        with self._connect() as db:
            return self._row(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def list(self, limit=100):
        with self._connect() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY submitted DESC LIMIT ?", (int(limit),)).fetchall()
            return [self._row(r) for r in rows]

    def events(self, job_id):
        with self._connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM job_events WHERE job_id=? ORDER BY id", (job_id,))]

    def claim(self, worker):
        with self.lock, self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY submitted,id LIMIT 1").fetchone()
            if row is None:
                db.execute('COMMIT'); return None
            now = time.time(); lease = secrets.token_urlsafe(18)
            deadline = now + float(row['limit_s'])
            db.execute("""UPDATE jobs SET status='running',started=?,worker=?,lease=?,heartbeat=?,
                       deadline=?,cancel_requested=NULL,attempt=attempt+1,error=NULL WHERE id=?""",
                       (now, worker, lease, now, deadline, row['id']))
            self._event(db, row['id'], 'leased', worker)
            db.execute('COMMIT')
            return self.get(row['id'])

    def heartbeat(self, job_id, lease):
        with self.lock, self._connect() as db:
            cur = db.execute("UPDATE jobs SET heartbeat=? WHERE id=? AND status='running' AND lease=?",
                             (time.time(), job_id, lease))
            return cur.rowcount == 1

    def cancel(self, job_id):
        with self.lock, self._connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None: return None
            now = time.time()
            if row['status'] == 'queued':
                db.execute("UPDATE jobs SET status='canceled',finished=?,error='canceled before start' WHERE id=?", (now, job_id))
                self._event(db, job_id, 'canceled', 'before start')
            elif row['status'] == 'running' and row['cancel_requested'] is None:
                db.execute("UPDATE jobs SET cancel_requested=?,error='cancellation requested' WHERE id=?", (now, job_id))
                self._event(db, job_id, 'cancel_requested')
            return self._row(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def request_deadline(self, job_id, lease):
        with self.lock, self._connect() as db:
            cur = db.execute("UPDATE jobs SET cancel_requested=COALESCE(cancel_requested,?),error='deadline exceeded' WHERE id=? AND status='running' AND lease=?",
                             (time.time(), job_id, lease))
            if cur.rowcount:
                self._event(db, job_id, 'deadline_exceeded')
            return cur.rowcount == 1

    def finish(self, job_id, lease, status, *, error=None):
        if status not in ('succeeded','failed','canceled'): raise ValueError(status)
        with self.lock, self._connect() as db:
            row = db.execute("SELECT status,cancel_requested FROM jobs WHERE id=? AND lease=?", (job_id, lease)).fetchone()
            if row is None or row['status'] != 'running': return False
            if row['cancel_requested'] is not None: status = 'canceled'
            detail = error if error is not None else status
            db.execute("UPDATE jobs SET status=?,finished=?,heartbeat=NULL,deadline=NULL,worker=NULL,lease=NULL,error=? WHERE id=? AND lease=?",
                       (status, time.time(), None if status == 'succeeded' else str(detail)[:2000], job_id, lease))
            self._event(db, job_id, status, str(detail)[:2000])
            return True


class Scheduler:
    def __init__(self, store: Store, workers=MAX_WORKERS, judge_fn=None):
        if not 1 <= int(workers) <= MAX_WORKERS:
            raise ValueError(f'workers must be between 1 and {MAX_WORKERS}')
        self.store, self.workers = store, int(workers)
        self.judge_fn = judge_fn
        self.pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix='winter-judge')
        self.stop_event = threading.Event(); self.controls = {}; self.control_lock = threading.Lock()
        self.thread = threading.Thread(target=self._loop, name='winter-scheduler', daemon=True); self.thread.start()

    @staticmethod
    def _judge(job):
        from .judge import judge
        return judge(Path(job['project']), Path(job['output']), job['seeds'], job['limit_s'])

    def _default_process(self, job, control):
        log = Path(job['output']).parent / (job['id'] + '.judge.log')
        log.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        command = [sys.executable, '-m', 'service.judge', str(job['project']), str(job['output']),
                   '--limit', str(job['limit_s']), '--seeds', *map(str, job['seeds'])]
        with log.open('ab') as stream:
            proc = subprocess.Popen(command, stdout=stream, stderr=stream, cwd=Path(__file__).parents[1])
            while proc.poll() is None:
                if control.is_set():
                    with contextlib.suppress(ProcessLookupError): proc.terminate()
                    try: proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        with contextlib.suppress(ProcessLookupError): proc.kill()
                        proc.wait()
                    raise RuntimeError('canceled or deadline exceeded')
                time.sleep(.1)
            if proc.returncode:
                raise RuntimeError(f'judge exited with status {proc.returncode}')

    def _run(self, job):
        lease = job['lease']; control = threading.Event()
        with self.control_lock: self.controls[job['id']] = control
        stop_heartbeat = threading.Event()
        def monitor():
            while not stop_heartbeat.wait(HEARTBEAT_PERIOD):
                row = self.store.get(job['id'])
                if not row or row['status'] != 'running': break
                if row['cancel_requested'] is not None or (row['deadline'] and time.time() >= row['deadline']):
                    if row['deadline'] and time.time() >= row['deadline']:
                        self.store.request_deadline(job['id'], lease)
                    control.set()
                elif not self.store.heartbeat(job['id'], lease): break
        beat = threading.Thread(target=monitor, name='heartbeat-'+job['id'], daemon=True); beat.start()
        try:
            if self.judge_fn is None: self._default_process(job, control)
            else: self.judge_fn(dict(job, cancel_event=control))
        except BaseException as exc:
            canceled = control.is_set() or (self.store.get(job['id']) or {}).get('cancel_requested') is not None
            self.store.finish(job['id'], lease, 'canceled' if canceled else 'failed', error=repr(exc))
        else:
            canceled = control.is_set() or (self.store.get(job['id']) or {}).get('cancel_requested') is not None
            self.store.finish(job['id'], lease, 'canceled' if canceled else 'succeeded', error='canceled' if canceled else None)
        finally:
            stop_heartbeat.set(); beat.join(timeout=2)
            with self.control_lock: self.controls.pop(job['id'], None)

    def _loop(self):
        futures = {}
        while not self.stop_event.is_set():
            for job_id, future in list(futures.items()):
                if future.done(): futures.pop(job_id, None)
            while len(futures) < self.workers:
                job = self.store.claim(f"{os.getpid()}:{len(futures)}")
                if job is None: break
                futures[job['id']] = self.pool.submit(self._run, job)
            self.stop_event.wait(.1)
        for f in futures.values():
            with contextlib.suppress(BaseException): f.result()

    def cancel(self, job_id):
        row = self.store.cancel(job_id)
        if row and row['status'] == 'running':
            with self.control_lock:
                if event := self.controls.get(job_id): event.set()
        return row

    def close(self):
        self.stop_event.set()
        with self.control_lock:
            for event in self.controls.values(): event.set()
        self.thread.join(timeout=8); self.pool.shutdown(wait=True, cancel_futures=False)


class Handler(BaseHTTPRequestHandler):
    timeout = 30
    def log_message(self, *args): pass
    def reply(self, status, value):
        body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', ('text/html' if isinstance(value, bytes) else 'application/json') + '; charset=utf-8')
        self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff'); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        route = self.server.route
        if self.path == route: return self.reply(200, self.server.page)
        if self.path == route+'jobs': return self.reply(200, {'jobs': self.server.store.list()})
        prefix = route+'jobs/'
        if self.path.startswith(prefix):
            tail = self.path[len(prefix):]
            if tail.endswith('/events'):
                job_id = tail[:-7]; return self.reply(200, {'events': self.server.store.events(job_id)})
            job = self.server.store.get(tail); return self.reply(200 if job else 404, job or {'error':'unknown job'})
        return self.reply(404, {'error':'not found'})
    def do_POST(self):
        route = self.server.route
        prefix = route+'jobs/'
        if self.path.startswith(prefix) and self.path[len(prefix):].endswith('/cancel'):
            job_id = self.path[len(prefix):-7]; job = self.server.scheduler.cancel(job_id)
            return self.reply(404 if job is None else 202, job or {'error':'unknown job'})
        if self.path != route: return self.reply(404, {'error':'not found'})
        if not self.server.slot.acquire(blocking=False): return self.reply(503, {'error':'another upload is in progress'})
        try: self.upload()
        finally: self.server.slot.release()
    def upload(self):
        if self.headers.get_content_type() != 'application/zip': return self.reply(415, {'error':'ZIP required'})
        value = self.headers.get('Content-Length')
        if value is None or not value.isdigit() or 'Transfer-Encoding' in self.headers: return self.reply(400, {'error':'Content-Length required'})
        size = int(value)
        if not 0 < size <= LIMIT: return self.reply(413, {'error':'ZIP exceeds 128 MiB limit'})
        try:
            blob = self.rfile.read(size)
            if len(blob) != size: return self.reply(400, {'error':'incomplete upload'})
            report = receive(blob, self.server.inbox)
            job = self.server.store.add(digest=report['sha256'], team=report['team'], task=report['task'], mode=report['mode'], project=self.server.inbox/(report['sha256']+'.zip'), output=self.server.results/report['sha256'], seeds=self.server.seeds, limit_s=self.server.limit_s)
        except (KeyError,TypeError,ValueError,zipfile.BadZipFile,zlib.error,NotImplementedError,OverflowError,RecursionError,EOFError) as exc:
            return self.reply(422, {'error':str(exc)[:200]})
        except OSError as exc: return self.reply(500, {'error':str(exc)[:200]})
        return self.reply(201 if report['created'] else 200, {'job_id':job['id'],'status':job['status'],**report})


def serve(inbox, results, database, *, port=8765, workers=MAX_WORKERS, seeds=(0,), limit_s=420):
    if not 1 <= int(workers) <= MAX_WORKERS: raise ValueError(f'workers must be between 1 and {MAX_WORKERS}')
    inbox, results = Path(inbox), Path(results); inbox.mkdir(mode=0o700,parents=True,exist_ok=True); results.mkdir(mode=0o700,parents=True,exist_ok=True)
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler); server.inbox,server.results=inbox,results
    server.store=Store(Path(database)); server.scheduler=Scheduler(server.store,workers); server.seeds,server.limit_s=list(seeds),float(limit_s)
    server.slot=threading.BoundedSemaphore(1); server.page=PAGE.read_bytes(); server.route='/'+secrets.token_urlsafe(24)+'/'
    original_close=server.server_close
    def close(): server.scheduler.close(); original_close()
    server.server_close=close; return server

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('inbox',type=Path); p.add_argument('results',type=Path); p.add_argument('--database',type=Path,default=None); p.add_argument('--port',type=int,default=8765); p.add_argument('--workers',type=int,default=MAX_WORKERS); p.add_argument('--seeds',type=int,nargs='+',default=[0]); p.add_argument('--limit',type=float,default=420); a=p.parse_args(); db=a.database or a.results/'queue.sqlite3'
    with serve(a.inbox,a.results,db,port=a.port,workers=a.workers,seeds=a.seeds,limit_s=a.limit) as httpd:
        print(f'http://127.0.0.1:{httpd.server_port}{httpd.route}',flush=True)
        try: httpd.serve_forever()
        except KeyboardInterrupt: pass
