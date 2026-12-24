"""Unix observer protocol, two real client processes and a synthetic, in-memory rig."""
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from contextlib import closing
import os
import numpy as np
from backends.replay import Replay
from runtime.history import History
from service.observer import Client, Server


def reader(path, channel):
    with Client(path) as c:
        with closing(c.subscribe('wrist')) as sub:
            channel.send((os.getpid(), next(sub)['seq']))
            row = next(sub)
            channel.send((row['seq'], row['rgb'].sum().item()))


def test_stream():
    ctx = get_context('spawn')
    with TemporaryDirectory() as d:
        path = Path(d) / 'feed.sock'
        h = History(clock=lambda: 40.)
        h.calibration['wrist'] = {'size': [128, 72]}
        rgb = np.arange(72*128*3, dtype=np.uint8).reshape((72,128,3))
        for i in range(40):
            h.push('wrist', i, rgb=rgb)
            h.push('state', i, q=np.full(6, i))
        with Server(path, h) as s:
            thread = Thread(target=s.serve_forever, daemon=True)
            thread.start()
            try:
                assert path.stat().st_mode & 0o777 == 0o600
                peers = []
                for _ in range(2):
                    parent, child = ctx.Pipe()
                    p = ctx.Process(target=reader, args=(path, child))
                    p.start()
                    peers.append((parent, p))
                for pipe, p in peers:
                    assert pipe.poll(10) and pipe.recv() == (p.pid,40)
                h.push('wrist', 40., rgb=rgb)
                for pipe, p in peers:
                    assert pipe.poll(5) and pipe.recv() == (41, int(rgb.sum()))
                    p.join(3)
                    assert p.exitcode == 0
                with Client(path) as c:
                    assert c.errors == {} and c.calibration == h.calibration
                    assert c.latest()['state']['age'] == 1
                    assert c.observe(streams=['wrist'])['wrist']['rgb'].flags.writeable is False
                    hist = c.history(streams=['state'])
                    assert list(hist) == ['state'] and len(hist['state']) == 30
                    assert np.all(hist['state'][0]['q'] == 10)
                    assert np.array_equal(c.history(1)['wrist'][0]['rgb'], rgb)
                    try:
                        next(c.subscribe('state', after=40, timeout=.05))
                        raise AssertionError('timeout expected')
                    except TimeoutError:
                        pass
                    try:
                        c.history(31)
                        raise AssertionError('history bound expected')
                    except ValueError:
                        pass
                    out = c.save_window(10, 40, Path(d)/'archive.zip')
                    assert out.stat().st_mode & 0o777 == 0o600
                    with Replay(out) as replay:
                        assert np.array_equal(replay.latest()['wrist']['rgb'],rgb)
                        assert len(replay.history()['state']) == 30
                    with closing(c.subscribe('state')) as sub:
                        assert next(sub)['seq'] == 40
                        for i in range(3):
                            h.push('state', 40.1 + i*.1, q=np.full(6, i))
                        assert next(sub)['skipped'] == 2
            finally:
                h.close()
                s.shutdown()
                thread.join()
        assert not path.exists()
        print('Two processes, ring, timeout, ZIP and replay OK')


if __name__ == '__main__':
    test_stream()
