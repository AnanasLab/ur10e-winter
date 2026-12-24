"""Queue lifecycle test with a fake judge. No Isaac process or robot access."""
import tempfile, time
from pathlib import Path
from service.queue import Store, Scheduler, MAX_WORKERS

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp); store = Store(root / 'queue.sqlite3')
    state = [0, 0]
    def fake_judge(job):
        state[0] += 1; state[1] = max(state[1], state[0])
        try:
            for _ in range(20):
                if job['cancel_event'].is_set(): return
                time.sleep(.02)
        finally: state[0] -= 1
    scheduler = Scheduler(store, workers=MAX_WORKERS, judge_fn=fake_judge)
    try:
        assert MAX_WORKERS == 2
        jobs = [store.add(digest=str(i), team='test', task='snowmen', mode='async',
                          project=root/'project.zip', output=root/str(i), seeds=[0], limit_s=1)
                for i in range(8)]
        time.sleep(.08)
        assert store.cancel(jobs[-1]['id'])['status'] == 'canceled'
        deadline = time.time() + 6
        while time.time() < deadline:
            rows = store.list(20)
            if all(row['status'] in ('succeeded', 'canceled') for row in rows): break
            time.sleep(.03)
        assert len(rows) == 8, rows
        assert all(row['status'] in ('succeeded', 'canceled') for row in rows), rows
        assert any(row['status'] == 'canceled' for row in rows)
        assert state[1] <= MAX_WORKERS, state
        running = [r for r in rows if r['status'] == 'running']
        assert not running
        assert all(store.events(r['id']) for r in rows)
        duplicate = store.add(digest='0', team='test', task='snowmen', mode='async',
                              project=root/'project.zip', output=root/'dup', seeds=[0], limit_s=1)
        assert duplicate['id'] == jobs[0]['id']
        try: Scheduler(store, workers=MAX_WORKERS + 1, judge_fn=fake_judge)
        except ValueError: pass
        else: raise AssertionError('three workers accepted')
    finally:
        scheduler.close()
print('queue OK')
