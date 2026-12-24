from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import numpy as np
import json,bisect
class Replay:
    """Lazy read-only playback. No commands or counterfactual simulation."""
    def __init__(self,path):
        self.file=ZipFile(path)
        self.info=json.loads(self.file.read('manifest.json'))
        self.streams=self.info['streams']
        self.t=self.info['end']
    def _row(self,row):
        r=dict(row)
        if 'file' in r:
            r['rgb']=np.load(BytesIO(self.file.read(r['file'])),allow_pickle=False)
            r['rgb'].flags.writeable=False
        if 'depth_file' in r:
            r['depth']=np.load(BytesIO(self.file.read(r['depth_file'])),allow_pickle=False)
            r['depth'].flags.writeable=False
        return r
    def subscribe(self,stream,after=0):
        for r in self.streams[stream]:
            if r['seq']>after:yield self._row(r)
    def seek(self,t):
        if not self.info['start']<=t<=self.info['end']:raise ValueError('outside recording')
        self.t=t
        return self.latest()
    def latest(self):
        out={}
        for name,rows in self.streams.items():
            i=bisect.bisect_right(rows,self.t,key=lambda r:r['t'])
            if i:out[name]=dict(self._row(rows[i-1]),age=self.t-rows[i-1]['t'])
        return out
    observe=latest
    def history(self,seconds=30):
        return {k:[self._row(r) for r in rows if self.t-seconds<=r['t']<=self.t] for k,rows in self.streams.items()}
    def close(self):self.file.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
