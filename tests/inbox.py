"""Temporary loopback server. No public network binding."""
import subprocess, tempfile, sys, json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from sorbonne_control.contest import parse, TASKS
with tempfile.TemporaryDirectory() as f:
    p=subprocess.Popen([sys.executable,'-m','sorbonne_control.contest','serve','--port','0','--inbox',f],stdout=subprocess.PIPE,text=True)
    try:
        url=p.stdout.readline().strip()
        assert b'sorbonne-policy-v1' in urlopen(url,timeout=5).read()
        for task in TASKS:
            blob=json.dumps(dict(task=task,team='Demo',format='sorbonne-policy-v1',code=Path('examples/observe.py').read_text())).encode()
            name=urlopen(Request(url,data=blob,headers={'Content-Type':'application/json'})).read().decode()
            assert (Path(f)/(name+'.json')).read_bytes()==blob
        try:urlopen(Request(url,data=b'{}',headers={'Content-Type':'application/json'}))
        except HTTPError as ex:assert ex.code==400
        else:raise AssertionError('invalid submission accepted')
        print('inbox OK',len(TASKS),flush=True)
    finally:p.terminate();p.wait()
