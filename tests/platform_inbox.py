"""Loopback HTTP test. No simulator or robot required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from http.client import HTTPConnection
from io import BytesIO
from zipfile import ZipFile
import json
from service.inbox import serve
from service.projects import pack, sha, validate

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    source = root / 'source'
    source.mkdir()
    (source / 'main.py').write_text('raise RuntimeError("never import")')
    (source / 'weights.onnx').write_bytes(b'test')
    pack(source, root/'archive.zip', 'ring', 'Aurora', 'main.py:run', 'gym', ['wrist'])
    blob = (root/'archive.zip').read_bytes()
    inbox = root/'inbox'
    with serve(inbox) as server:
        t = Thread(target=server.serve_forever, daemon=True)
        t.start()
        def request(data=None, path=None, mime='application/zip'):
            c = HTTPConnection('127.0.0.1', server.server_port, timeout=5)
            c.request('GET' if data is None else 'POST', path or server.route, data,
                      headers={'Content-Type':mime})
            r = c.getresponse()
            body = r.read()
            c.close()
            return r.status, (json.loads(body) if r.status != 200 or data else body.decode())
        try:
            assert request(path='/')[0] == 404
            assert 'Сдача проекта' in request()[1]
            assert request(blob, mime='text/plain')[0] == 415
            assert request(b'broken')[0] == 422
            for key, value in [('main.py', b'changed'), ('../escaped', b'no'),
                               ('winter.json', b'{}'), ('winter.json', b'{"entry":1}')]:
                buf = BytesIO()
                with ZipFile(BytesIO(blob)) as old, ZipFile(buf, 'w') as new:
                    for k in old.namelist():
                        if k != key:
                            new.writestr(k, old.read(k))
                    new.writestr(key, value)
                assert request(buf.getvalue())[0] == 422
            assert not list(inbox.iterdir())
            code, result = request(blob)
            assert code == 201 and result['created'] and not result['ranked']
            assert result['weights'] == 1 and result['sha256'] == sha(blob)
            code, result = request(blob)
            assert code == 200 and not result['created']
            path, = inbox.iterdir()
            assert path.name == sha(blob)+'.zip' and path.read_bytes() == blob
            assert validate(path.read_bytes(), root/'project')['team'] == 'Aurora'
        finally:
            server.shutdown()
            t.join()
print('Inbox OK')
