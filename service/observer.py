"""Owner-only Unix socket for a single stand observer. No arm inputs or RPC dispatch."""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import socketserver
import time
import zipfile

import numpy as np
from runtime.history import encode


def _send(f, header):
    f.write(encode(header).encode() + b'\n')


def _send_sample(f, sample):
    row = sample.copy()
    rgb = row.pop('rgb', None)
    depth = row.pop('depth', None)
    if rgb is not None: row['_shape'] = rgb.shape
    if depth is not None: row['_depth_shape'] = depth.shape
    _send(f, row)
    if rgb is not None: f.write(memoryview(rgb).cast('B'))
    if depth is not None: f.write(memoryview(np.ascontiguousarray(depth, dtype=np.float32)).cast('B'))


def _receive(f):
    line = f.readline(1 << 20)
    if not line.endswith(b'\n'):
        raise EOFError('observer disconnected')
    row = json.loads(line)
    if 'failure' in row:
        if row.get('timeout'):
            raise TimeoutError(row['failure'])
        raise ValueError(row['failure'])
    return row


def _sample(f):
    row = _receive(f)
    if '_shape' in row:
        shape = row.pop('_shape')
        size = math.prod(shape)
        if not 0 < size <= 64 * 1024**2:
            raise ValueError('invalid image')
        row['rgb'] = np.frombuffer(f.read(size), np.uint8).reshape(shape)
    if '_depth_shape' in row:
        shape = row.pop('_depth_shape')
        size = math.prod(shape)
        if not 0 < size <= 64 * 1024**2:
            raise ValueError('invalid depth')
        row['depth'] = np.frombuffer(f.read(size * 4), np.float32).reshape(shape)
    for key in ('q', 'v', 'tcp', 'offset', 'q_image', 'T_base_camera'):
        if row.get(key) is not None:
            row[key] = np.asarray(row[key], dtype=float)
    return row


class _Reader(socketserver.StreamRequestHandler):
    timeout = 30

    def handle(self):
        try:
            self.reply(json.loads(self.rfile.readline(4096)))
        except ConnectionError:
            return
        except (KeyError, TypeError, ValueError, TimeoutError, OverflowError) as err:
            with contextlib.suppress(OSError):
                _send(self.wfile, dict(failure=str(err), timeout=isinstance(err, TimeoutError)))

    def reply(self, request):
        h = self.server.source
        f = self.wfile
        op = request['op']
        if op == 'info':
            return _send(f, dict(calibration=h.calibration, errors=dict(h.errors)))
        if op == 'subscribe':
            key = request['stream']
            if key not in h.calibration and key != 'state':
                raise ValueError('unknown stream')
            timeout = float(request['timeout'])
            if not 0 < timeout <= 60:
                raise ValueError('invalid timeout')
            for sample in h.subscribe(key, int(request['after']), timeout):
                _send_sample(f, sample)
                # Pull the next fresh sample only when the consumer is ready.
                if self.rfile.read(1) != b'+':
                    return
            return _send(f, dict(stopped=True))
        if op == 'save':
            start, end = float(request['start']), float(request['end'])
            if not math.isfinite(end - start) or not 0 < end - start <= h.keep:
                raise ValueError('window')
            data = h.history(end - start, end)
            _send(f, dict(format='zip'))
            # No path ever comes from the client. Stream the ZIP straight to it.
            return h.write_window(f, start, end, data)
        if op == 'latest':
            data = {k: [r] for k, r in h.latest().items()}
        elif op == 'history':
            data = h.history(float(request['seconds']), request['end'])
        else:
            raise ValueError('unknown request')
        streams = request['streams']
        if streams is not None:
            data = {k: data[k] for k in streams if k in data}
        _send(f, {k: len(v) for k, v in data.items()})
        for rows in data.values():
            for sample in rows:
                _send_sample(f, sample)


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, path, source):
        path = Path(path)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = path.parent.stat()
        if st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise PermissionError('use a dedicated owner-only directory (0700)')
        self.source = source
        self.path = path
        super().__init__(str(path), _Reader)
        path.chmod(0o600)
        self.inode = path.stat().st_ino

    def server_close(self):
        super().server_close()
        with contextlib.suppress(FileNotFoundError):
            if getattr(self, 'inode', None) == self.path.lstat().st_ino:
                self.path.unlink()


class Client:
    """Each call has its own connection. A blocked subscription cannot stall another reader."""
    def __init__(self, socket_path):
        self.socket_path = str(socket_path)
        self.closed = False

    @contextlib.contextmanager
    def _request(self, op, **args):
        if self.closed:
            raise RuntimeError('client closed')
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(max(35, args.get('timeout', 0) + 2))
            sock.connect(self.socket_path)
            sock.sendall(encode(dict(op=op, **args)).encode() + b'\n')
            with sock.makefile('rwb') as f:
                yield f

    def observe_live(self):
        return self

    @property
    def calibration(self):
        with self._request('info') as f:
            return _receive(f)['calibration']

    @property
    def errors(self):
        with self._request('info') as f:
            return _receive(f)['errors']

    def latest(self, *, streams=None):
        with self._request('latest', streams=streams) as f:
            return {k: _sample(f) for k in _receive(f)}

    observe = latest

    def history(self, seconds=30, end=None, *, streams=None):
        with self._request('history', seconds=seconds, end=end, streams=streams) as f:
            return {k: [_sample(f) for _ in range(n)] for k, n in _receive(f).items()}

    def subscribe(self, stream, after=0, timeout=3):
        with self._request('subscribe', stream=stream, after=after, timeout=timeout) as f:
            while not self.closed:
                row = _sample(f)
                if row.get('stopped'):
                    return
                yield row
                if not self.closed:
                    f.write(b'+')
                    f.flush()

    def save_window(self, start, end, dest=None):
        dest = Path(dest or ('window-%d.zip' % time.time_ns()))
        with self._request('save', start=start, end=end) as f:
            if _receive(f).get('format') != 'zip':
                raise ValueError('expected ZIP')
            with open(dest, 'xb', opener=lambda name, flags: os.open(name, flags, 0o600)) as out:
                try:
                    shutil.copyfileobj(f, out, length=1024**2)
                    out.flush()
                    with zipfile.ZipFile(dest) as z:
                        z.getinfo('manifest.json')
                except BaseException:
                    dest.unlink(missing_ok=True)
                    raise
        return dest

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('socket', type=Path)
    parser.add_argument('--recording',type=Path,help='Optional telemetry archive. Live viewing does not record video.')
    args = parser.parse_args()
    from backends.real import Observer

    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    try:
        with Observer(recording=args.recording) as source, Server(args.socket, source) as server:
            print('Reading stand at', args.socket, flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
