from backends.real import Observer
from backends.replay import Replay
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time,numpy as np,json
out=Path('demo');out.mkdir(exist_ok=True)
with Observer() as env:
 def reader():
    stream=env.subscribe('wrist',timeout=12)
    return [next(stream)['seq'] for _ in range(10)]
 with ThreadPoolExecutor(2) as pool:
    both=[pool.submit(reader) for _ in range(2)]
    time.sleep(6)
    print('streams',list(env.latest()),'errors',env.errors,{k:(f.count,f.error,f.profile) for k,f in env.feeds.items()},flush=True)
    time.sleep(31)
    now=time.monotonic()
    report={'readers':[f.result() if not f.exception() else str(f.exception()) for f in both], 'errors':env.errors}
    for k,rows in env.history().items():
        if not rows:continue
        report[k]=dict(count=len(rows),duration=rows[-1]['t']-rows[0]['t'],max_gap=float(np.diff([r['t'] for r in rows]).max()),with_pose=sum(r.get('q_image') is not None for r in rows))
    print(report,flush=True)
    file=env.save_window(now-2,now-.2,out/('capture-%d.zip'%time.time_ns()))
    with Replay(file) as rep:
        saved=rep.latest()
        assert 'state' in saved and len(saved)>=5
        for k,r in saved.items():
            original=next(x for x in env.history(5)[k] if x['seq']==r['seq'])
            if 'rgb' in r:assert np.array_equal(original['rgb'],r['rgb'])
        report['replay']=list(saved)
        report['q']=saved['state']['q']
    (out/'observation.json').write_text(json.dumps(report,indent=2))
    print('Replay OK',file,flush=True)
