"""Append-only recording. One ordered writer, bounded memory and exact RGB."""
from queue import Queue, Full
from threading import Thread, BoundedSemaphore
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,sqlite3,time
import numpy as np
from .history import encode

def _png(rgb):
    import cv2
    ok, packed = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                              [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok: raise OSError("PNG encoding failed")
    return packed

class Archive:
    """One file per session. A full disk/backlog produces an explicit failure."""
    def __init__(self, path, calibration):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.path.touch(mode=0o600,exist_ok=False)
        # RTDE can deliver a burst after camera startup or a slow commit.
        # Keep one ordered FIFO with room for ~8 s at 500 Hz. Never let
        # the extra metadata capacity translate into gigabytes of raw RGB.
        self.pending=Queue(4096)
        self.image_slots=BoundedSemaphore(128)
        self.error=None
        self.closed=False
        self.pool=ThreadPoolExecutor(4)
        self.worker=Thread(target=self._write,daemon=True)
        self.worker.start()
        import hashlib
        manifest=Path(__file__).resolve().parents[1]/'winter.sha256'
        self.put('calibration',0,dict(cameras=json.loads(encode(calibration)),utc=time.time(),
                   monotonic=time.monotonic(),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()
                   if manifest.exists() else None))
    def _write(self):
        try:
            db=sqlite3.connect(self.path)
            try:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("PRAGMA synchronous=NORMAL")
                db.execute("CREATE TABLE samples(stream TEXT, t REAL, meta TEXT, rgb BLOB)")
                db.execute("CREATE INDEX times ON samples(stream,t)")
                last=time.monotonic()
                while True:
                    row=self.pending.get()
                    if row is None:break
                    kind,t,data,image,on_commit=row
                    blob=None if image is None else memoryview(image.result())
                    db.execute("INSERT INTO samples VALUES(?,?,?,?)",(kind,t,encode(data),blob))
                    if image is not None:self.image_slots.release()
                    if on_commit is not None or time.monotonic()-last>=1:
                        db.commit()
                        last=time.monotonic()
                        if on_commit is not None:
                            # The export must see the terminal event and all prior PNGs.
                            # Its failure cannot invalidate a committed recording.
                            try:on_commit()
                            except Exception:
                                import logging
                                logging.exception("Could not start post-recording task for %s", self.path)
                db.commit()
            finally:db.close()
        except BaseException as e:self.error=e
    def put(self,kind,t,data,image=None,*,on_commit=None):
        if self.error:raise RuntimeError('recording failed') from self.error
        if self.closed:raise RuntimeError("archive closed")
        if image is not None and not self.image_slots.acquire(blocking=False):
            self.error=BufferError("recording image backlog")
            raise self.error
        try:
            future=self.pool.submit(_png,image) if image is not None else None
            self.pending.put_nowait((kind,t,data,future,on_commit))
        except Exception as e:
            if image is not None:self.image_slots.release()
            self.error=BufferError("recording backlog") if isinstance(e,Full) else e
            if isinstance(e,Full):raise self.error from e
            raise
    def close(self):
        if not self.closed:
            self.closed=True
            while self.worker.is_alive():
                try:self.pending.put(None,timeout=.1);break
                except Full:pass
            self.worker.join()
            self.pool.shutdown()
        if self.error:raise RuntimeError('incomplete recording') from self.error
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def samples(path,stream,start=-float('inf'),end=float('inf')):
    """Stream an arbitrary window without materializing the full session."""
    import cv2
    db=sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True)
    try:
        for t,meta,blob in db.execute('SELECT t,meta,rgb FROM samples WHERE stream=? AND t BETWEEN ? AND ? ORDER BY t,rowid',(stream,start,end)):
            row=dict(json.loads(meta),t=t)
            if blob is not None:
                pixels=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
                row['rgb']=cv2.cvtColor(pixels,cv2.COLOR_BGR2RGB)
            yield row
    finally:db.close()
