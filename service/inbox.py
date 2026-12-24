"""Loopback-only ZIP drop. Uploading never executes or extracts a submission."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import BoundedSemaphore
import json
import os
from pathlib import Path
import secrets
from tempfile import NamedTemporaryFile
import zipfile
import zlib

from .projects import LIMIT, sha, validate

PAGE = Path(__file__).resolve().parents[1] / 'web' / 'index.html'


def receive(blob, folder):
    meta = validate(blob)
    digest = sha(blob)
    target = folder / (digest + '.zip')
    # Publish only complete, validated files. Re-sending a project is idempotent.
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(blob)
            tmp.flush()
            os.fsync(tmp.fileno())
            try:
                os.link(name, target)
                created = True
            except FileExistsError:
                if target.is_symlink() or sha(target.read_bytes()) != digest:
                    raise OSError('inbox conflict')
                created = False
        finally:
            name.unlink(missing_ok=True)
    return dict(created=created, sha256=digest, team=meta['team'], task=meta['task'],
                entry=meta['entry'], cameras=meta['cameras'], weights=len(meta['weights']),
                files=len(meta['files']), mode=meta['mode'], ranked=False)


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        pass  # do not print the private path to the access log

    def reply(self, status, value):
        html = isinstance(value, bytes)
        body = value if html else json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', ('text/html' if html else 'application/json') + '; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != self.server.route:
            return self.reply(404, dict(error='Проверьте ссылку из терминала.'))
        self.reply(200, self.server.page)

    def do_POST(self):
        if self.path != self.server.route:
            return self.reply(404, dict(error='Проверьте ссылку из терминала.'))
        if not self.server.slot.acquire(blocking=False):
            return self.reply(503, dict(error='Идёт другая загрузка. Повторите через несколько секунд.'))
        try:
            self.upload()
        finally:
            self.server.slot.release()

    def upload(self):
        if self.headers.get_content_type() != 'application/zip':
            return self.reply(415, dict(error='Выберите архив ZIP.'))
        lengths = self.headers.get_all('Content-Length', [])
        if len(lengths) != 1 or not lengths[0].isdigit() or len(lengths[0]) > 10 or 'Transfer-Encoding' in self.headers:
            return self.reply(400, dict(error='Не удалось определить размер файла.'))
        size = int(lengths[0])
        if not 0 < size <= LIMIT:
            return self.reply(413, dict(error='Нужен непустой ZIP до 128 МиБ.'))
        try:
            blob = self.rfile.read(size)
            if len(blob) != size:
                return self.reply(400, dict(error='Передача прервалась. Попробуйте ещё раз.'))
            report = receive(blob, self.server.folder)
        except (KeyError, TypeError, ValueError, zipfile.BadZipFile, zlib.error, NotImplementedError,
                OverflowError, RecursionError, EOFError) as exc:
            detail = str(exc)[:96] if type(exc) is ValueError else 'ZIP / winter.json'
            return self.reply(422, dict(error='Проверьте проект и пересоберите архив через service.projects. Причина — ' + detail))
        except OSError:
            return self.reply(500, dict(error='Не удалось записать файл. Проверьте папку приёма.'))
        self.reply(201 if report['created'] else 200, report)


def serve(folder, port=0):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    page = PAGE.read_bytes()
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.slot = BoundedSemaphore(1)
    server.folder = folder
    server.page = page
    server.route = '/' + secrets.token_urlsafe(24) + '/'
    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    with serve(args.folder, args.port) as httpd:
        print(f'http://127.0.0.1:{httpd.server_port}{httpd.route}', flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
