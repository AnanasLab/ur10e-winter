"""One writer per stream. Snapshots hold immutable arrays while deque entries expire."""
from collections import defaultdict,deque
from contextlib import contextmanager
from threading import Condition
import time, json, zipfile, io, os
from pathlib import Path
import numpy as np

def encode(x):
    return json.dumps(x,default=lambda v:v.tolist(),allow_nan=False,separators=(',',':'))

class History:
    def __init__(self,seconds=30,clock=time.monotonic):
        self.archive=None
        self._video=None
        self.keep=seconds
        self.clock=clock
        self.rows=defaultdict(deque)
        self.seq=defaultdict(int)
        self.condition=Condition()
        self.stopped=False
        self.errors={}
        self.calibration={}
    def _record(self, row):
        self.archive.put(row['stream'],row['t'],
                         {k:v for k,v in row.items() if k not in ('t','rgb','depth')},row.get('rgb'))

    @contextmanager
    def attempt_video(self, cameras):
        """Keep the first fresh observation and the live feeds through the last step."""
        with self.condition:
            if self._video is not None:
                raise RuntimeError("Attempt already active")
            start=self.clock()
            # Proxy has waited for fresh exposures after HOME. Seed only those
            # requested frames, never the history accumulated during setup.
            since={}
            for key in dict.fromkeys(cameras):
                row=self.rows[key][-1]
                self._record(row)
                since[key]=row['t']
            self._video=(start,since)
        try:
            yield
        finally:
            with self.condition:
                self._video=None

    def push(self,key,t,**values):
        with self.condition:
            d=self.rows[key]
            if d and t<=d[-1]['t']: return
            self.seq[key]+=1
            d.append(dict(stream=key,t=float(t),seq=self.seq[key],**values))
            if self.archive:
                if 'rgb' not in values:
                    self._record(d[-1])
                elif self._video is not None:
                    start,since=self._video
                    if t>=since.get(key,start):
                        self._record(d[-1])
            while d and t-d[0]['t']>self.keep+.25:d.popleft()
            self.condition.notify_all()
    def history(self,seconds=30,end=None):
        if not 0<seconds<=self.keep: raise ValueError('window outside buffer')
        end=self.clock() if end is None else float(end)
        with self.condition:
            samples={k:list(d) for k,d in self.rows.items()}
        return {k:[r for r in d if end-seconds<=r['t']<=end] for k,d in samples.items()}
    def latest(self):
        now=self.clock()
        with self.condition:
            return {k:dict(d[-1],age=now-d[-1]['t']) for k,d in self.rows.items() if d and now-d[-1]['t']<=self.keep}
    observe=latest
    def subscribe(self,stream,after=0,timeout=3):
        while not self.stopped:
            with self.condition:
                if not self.condition.wait_for(lambda:self.stopped or (self.rows[stream] and self.rows[stream][-1]['seq']>after),timeout):
                    raise TimeoutError(stream)
                if self.stopped:return
                v=self.rows[stream][-1]
                row=dict(v,skipped=max(0,v['seq']-after-1) if after else 0)
                after=v['seq']
            yield row
    def save_window(self,start,end,dest=None):
        if not np.isfinite([start,end]).all() or end<=start or end-start>self.keep: raise ValueError('window')
        data=self.history(end-start,end)
        dest=Path(dest or ('window-%d.zip'%time.time_ns()))
        self.write_window(dest,start,end,data)
        return dest
    def write_window(self,dest,start,end,data):
        manifest=dict(start=start,end=end,errors=dict(self.errors),calibration=self.calibration,streams={},gaps={})
        with zipfile.ZipFile(dest,'x',allowZip64=True) as z:
            for name in set(self.calibration)|set(data)|{'state'}:
                rows=data.get(name,[])
                stamps=[start]+[r['t'] for r in rows]+[end]
                limit=.020 if name=='state' else .16
                manifest['gaps'][name]=[[a,b] for a,b in zip(stamps,stamps[1:]) if b-a>limit]
                packed=manifest['streams'][name]=[]
                for r in rows:
                    row=dict(r)
                    if 'rgb' in row:
                        image=row.pop('rgb')
                        row['file']=f"{name}/{r['seq']}.npy"
                        with z.open(row['file'],'w') as f:np.lib.format.write_array(f,image,allow_pickle=False)
                    if 'depth' in row:
                        depth=row.pop('depth')
                        row['depth_file']=f"{name}/{r['seq']}.depth.npy"
                        with z.open(row['depth_file'],'w') as f:np.lib.format.write_array(f,np.asarray(depth,dtype=np.float32),allow_pickle=False)
                    packed.append(row)
            z.writestr('manifest.json',encode(manifest))
    def close(self):
        with self.condition:
            self.stopped=True
            self.condition.notify_all()
