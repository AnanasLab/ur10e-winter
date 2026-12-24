"""Offline session, with a real observer socket and archive but no device calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import sdk
from runtime.archive import Archive
from runtime.history import History
from runtime.stand import Proxy
from service import stand_session


def image(t):
    return np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3) + t


def joints(t):
    return (np.arange(6) + t) / 100.


def check(rows, stream, times):
    rows = list(rows)
    assert [r['t'] for r in rows] == list(times)
    for t, row in zip(times, rows):
        assert row['seq'] == t + 1 and row['stream'] == stream
        if stream == 'state':
            np.testing.assert_array_equal(row['q'], joints(t))
        else:
            assert row['arrival'] == t + .125
            np.testing.assert_array_equal(row['q_image'], joints(t))
            np.testing.assert_array_equal(row['rgb'], image(t))


def test_session_archive():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        database = root / 'session.sqlite'
        sock = root / 'observe.sock'
        now = 0
        source = History(clock=lambda: now)
        source.calibration['wrist'] = {'size': [12, 8]}

        def emit(times):
            nonlocal now
            for now in times:
                source.push('state', now, q=joints(now))
                source.push('wrist', now, rgb=image(now), q_image=joints(now),
                            arrival=now + .125)

        attempts = []
        def attempt(job, *, observer):
            assert observer is source and job.recording is None
            attempts.append(job.project.name)
            frames = {'one.zip': range(2, 5), 'two.zip': range(13, 39)}[job.project.name]
            def policy(proc, gym):
                assert gym
                # Another camera can still deliver a delayed exposure from idle.
                source.push('left', frames.start-.25, rgb=image(frames.start))
                source.push('left', frames.start+.25, rgb=image(frames.start))
                emit(frames[1:])
                if job.project.name == 'two.zip':
                    raise TimeoutError('simulated interruption')
            # Run the production attempt lifecycle. Only the hardware and
            # participant are replaced. Initialize emits a fresh post-HOME frame.
            proxy = SimpleNamespace(virtual=False, hw=SimpleNamespace(observer=source,pos=0),
                    cameras=['wrist'], initialize=lambda:emit(frames[:1]), policy=policy,
                    snapshot=source.latest, close=lambda:None, state={'q':joints(0)}, ids={},
                    start=0, termination='finished', missed_deadlines=0)
            try:
                Proxy.run(proxy, SimpleNamespace(), 'gym')
            except TimeoutError:
                assert job.project.name == 'two.zip'
            else:
                assert job.project.name == 'one.zip'

        commands = iter(['one.zip', 'two.zip', 'exit'])
        def read(prompt):
            command = next(commands)
            emit({'one.zip': range(2), 'two.zip': range(5, 13), 'exit': range(39, 45)}[command])
            with sdk.observe_live(sock) as live:
                assert live.calibration == source.calibration
                check([live.latest()['wrist']], 'wrist', [now])
                if command == 'exit':
                    # Both the first attempt and the entire idle gap have expired.
                    assert source.rows['wrist'][0]['t'] == 14
                    check(live.history()['state'], 'state', range(14, 45))
                    window = live.save_window(38, 42, root / 'recent.zip')
                    with sdk.replay(window) as playback:
                        check(playback.history()['wrist'], 'wrist', range(38, 43))
            return command

        with Archive(database, source.calibration) as archive, \
                patch.object(stand_session, 'dispatch', attempt):
            source.archive = archive
            stand_session.session(root, source, limit=420, read=read)
            source.close()

        assert attempts == ['one.zip', 'two.zip'] and not sock.exists()
        assert list(sdk.samples(database, 'calibration'))[0]['cameras'] == source.calibration
        check(sdk.samples(database,'state'), 'state', range(45))
        check(sdk.samples(database,'wrist'), 'wrist', [*range(2,5),*range(13,39)])
        assert not list(sdk.samples(database,'wrist',start=4.5,end=12.5))
        assert [f['t'] for f in sdk.samples(database,'left')] == [2.25, 13.25]
        print('2 attempts including interruption, 29/29 wrist frames, 0/16 idle frames, '
              '45/45 states, delayed camera, live history and explicit ZIP OK')


def test_telemetry_burst():
    # Hold the single writer while one second of RTDE arrives. Frame
    # encoding must stay bounded, and no state may be dropped or reordered.
    waiting, resume = Event(), Event()
    def stall():
        waiting.set()
        resume.wait(5)

    with TemporaryDirectory() as directory:
        db = Path(directory) / 'burst.sqlite'
        with Archive(db, {}) as archive:
            archive.put('marker', 0, {}, on_commit=stall)
            try:
                assert waiting.wait(3)
                for i in range(500):
                    archive.put('state', i / 500, dict(seq=i))
                archive.put('wrist', 1, {}, image(1))
            finally:
                resume.set()
        assert [r['seq'] for r in sdk.samples(db, 'state')] == list(range(500))
        assert len(list(sdk.samples(db, 'wrist'))) == 1
        print('500/500 buffered states in order and one frame OK')


if __name__ == '__main__':
    test_telemetry_burst()
    test_session_archive()
