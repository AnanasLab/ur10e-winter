"""Cross-check Winter physics against a recorded reference or the legacy substep path."""
from pathlib import Path
import argparse, hashlib, json
from contextlib import redirect_stdout
import io
import numpy as np
from probe import assembled
from winter_pick import check
from sorbonne_control import Env
from sorbonne_control.tasks import make
from sorbonne_control.layout import INV
from sorbonne.model import RUBBER_PADS

def run(env, out):
    results = {}
    def begin():
        nonlocal trace, closed, loads
        trace = hashlib.sha256()
        closed = []
        loads = []
    def tick(e):
        sc = e.scene
        forces = [sc.pad_loads[k] for k in sorted(RUBBER_PADS)]
        loads.append(forces)
        if sc.pinched:
            closed.append(e.tick)
        for v in (e.controller.x, e.controller.v, forces, sc.truth["lead"]):
            trace.update(np.asarray(v, dtype='<f8').tobytes())
        trace.update(str(sorted(sc.contacts)).encode())
        for key, obj in sorted(sc.truth["objects"].items()):
            trace.update(key.encode())
            for field in ("pose", "velocity"):
                trace.update(np.asarray(obj[field], dtype='<f8').tobytes())
    def save(name, result):
        row = dict(ticks=env.tick, trace=trace.hexdigest(),
                   pinch_ticks=len(closed), first_pinch=closed[:1],
                   peak_N=np.max(loads, axis=0).tolist(), result=result)
        results[name] = row
        print(name, row["ticks"], row["first_pinch"], row["trace"][:12],
              result.get("score", result.get("lift_mm")), flush=True)
        out.write_text(json.dumps(results, sort_keys=True, indent=2))
    env.on_tick = tick
    trace = closed = loads = None
    for mode,item,w,opening,z in [('ornaments','ball1',.065,.094,.018),
                                  ('snowmen','base0',.076,.096,.036)]:
        begin()
        with redirect_stdout(io.StringIO()):
            lift = check(env, mode, item, w, opening, z, 0.)
        assert lift > .05 and closed and not env.scene.pinched and not env.blocked, (
            item, lift, len(closed), env.scene.pinched, env.controller.why)
        assert min(np.max(loads, axis=0)) > 1
        save('pick_'+item, dict(lift_mm=1000*float(lift)))
    for mode in ('snowmen','ornaments'):
        for solved in (False, True):
            task = make(mode, 37, count=5 if mode=='snowmen' else 10,
                        extra=0 if mode=='snowmen' else 3, diameter=80)
            if solved:
                assembled(task.specs)
            begin()
            env.reset(task.props())
            task.attach(env)
            env.advance(10)
            r=task.finish(env)
            assert r['score']==r['maximum']*solved and task.elapsed==4*env.tick, (mode, solved, r)
            save(mode+('_full' if solved else '_empty'), r)
    for mode in ('ring','tree','gifts'):
        begin()
        task=make(mode,0,demo=True)
        env.reset(task.props())
        task.attach(env)
        env.advance(18)
        r=task.finish(env)
        assert task.elapsed==4*env.tick
        save(mode,r)
    return results

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--compare',type=Path)
    p.add_argument('--legacy',action='store_true')
    a=p.parse_args()
    with Env(quality='off') as e:
        if a.legacy:
            e.scene.fast_physics=False
        data=run(e,a.out)
    if a.compare:
        old=json.loads(a.compare.read_text())
        diff={k:[key for key,v in row.items() if old[k][key]!=v]
              for k,row in data.items() if old[k]!=row}
        assert not diff and data.keys()==old.keys(),diff
        print('identical',len(data),'episodes',sum(x['ticks'] for x in data.values()),'ticks')
