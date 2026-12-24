"""Exercise automatic stand exports without opening devices or a participant process."""
import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from backends.real import Observer
from runtime.archive import Archive, samples
from service.dispatch import execute
from service.projects import CAMS
from sorbonne import CAMERAS
from sorbonne_control.station import DELAYS

KEYS = ('wrist', 'left', 'right', 'shoulder_down', 'shoulder_up')
VERIFY = Path(__file__).resolve().parents[1] / 'video' / 'verify.py'


def wait_summary(out, deadline):
    summary = out / 'video' / 'summary.json'
    log = out / 'video.log'
    while not summary.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f'{out.name}: ' + (log.read_text() if log.exists() else 'no video.log'))
        time.sleep(.05)
    assert log.exists()
    return json.loads(summary.read_text())


def test_attempt_video():
    assert set(CAMS) == set(CAMERAS) == set(KEYS[:-1])
    source = Observer()  # No __enter__ or observe_live. Supply pixels via the normal callback.
    source.calibration['shoulder_up'] = dict(size=[1280, 720], pose=None, delay=None)
    meta = dict(mode='gym', cameras=['wrist'])
    cases = {'success': 'complete', 'abort': 'complete', 'missing': 'incomplete', 'early': 'empty'}

    def frame(value, keys=KEYS):
        t = time.monotonic()
        source.push('state', t, q=np.zeros(6), v=np.zeros(6), normal=True)
        for i, key in enumerate(keys):
            w, h = source.calibration[key]['size']
            source.image(i, key, t + DELAYS.get(key, 0), np.full((h, w, 3), value, np.uint8))

    def run(proc, mode):
        assert proc.archive is source.archive and mode == 'gym'
        if name == 'early':
            raise InterruptedError('before first frame')
        keys = KEYS[:-1] if name == 'missing' else KEYS
        frame(1, keys)  # First requested observation after HOME.
        with source.attempt_video(meta['cameras']):
            frame(2, keys)
            frame(3, keys)
            if name == 'abort':
                raise InterruptedError('during attempt')
        return dict(termination='finished')

    with TemporaryDirectory() as directory:
        root = Path(directory)
        db = root / 'session.sqlite'
        with Archive(db, source.calibration) as source.archive, \
                patch('backends.stand.hardware.Hardware', return_value=SimpleNamespace(observer=source)), \
                patch('service.worker.Project'), patch('backends.stand.process.run_stand') as controller:
            controller.side_effect = lambda hw,src,proc,cams,mode,*args: run(proc,mode)
            for name in cases:
                frame(0)  # Idle between attempts.
                args = SimpleNamespace(backend='real', out=root / name, limit=420.)
                args.out.mkdir()
                try:
                    result = execute(root, meta, args, lambda *a, **kw: None, observer=source)
                except InterruptedError:
                    assert name in ('abort', 'early')
                else:
                    assert name in ('success', 'missing') and result['termination'] == 'finished'
            frame(0)
            assert not source.errors
            # The shared SQLite writer is still open. Do not trigger an export manually.
            deadline = time.monotonic() + 90
            for name, status in cases.items():
                dest = root / name / 'video'
                info = wait_summary(dest.parent, deadline)
                print(name,info['status'],info['encoder'],info['quality'],len(info['streams']),'videos',flush=True)
                assert info['status'] == status and info['run'] == name, info
                keys = KEYS if status == 'complete' else KEYS[:-1] if status == 'incomplete' else ()
                assert {p.stem for p in dest.glob('*.mp4')} == set(keys)
                if keys:
                    assert info['quality'] == 28 and info['source'] == 'stand'
                    assert set(info['missing_cameras']) == set(KEYS) - set(keys)
                    assert {s['camera']: s['frames'] for s in info['streams']} == {
                        k: 3 if k == 'wrist' else 2 for k in keys}
                    check = subprocess.run([sys.executable, VERIFY, db, dest], capture_output=True,
                                           text=True, timeout=30)
                    if status == 'complete':
                        assert check.returncode == 0, check.stderr
                    else:
                        assert check.returncode and 'shoulder_up' in check.stderr
        assert [r['run'] for r in samples(db, 'result')] == ['success', 'missing']
        assert [r['run'] for r in samples(db, 'abort')] == ['abort', 'early']
        for key in KEYS:
            values = [r['rgb'][0, 0, 0] for r in samples(db, key)]
            assert values == ([1, 2, 3] if key == 'wrist' else [2, 3]) * (2 if key == 'shoulder_up' else 3)
        print('Live archive: 5+5+4+0 videos, quality 28, no idle frames, no device access')


if __name__ == '__main__':
    test_attempt_video()
