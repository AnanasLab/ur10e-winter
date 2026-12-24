"""Validate the dispatched project and both Winter judge records. Never run or rescore a policy."""
from pathlib import Path
from collections import Counter
from statistics import median
import hashlib, json, zipfile, sys

ROOT = Path(__file__).resolve().parents[1]

def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def verify(path):
    for row in (ROOT/path).read_text().splitlines():
        expected, file = row.split(maxsplit=1)
        if sha(ROOT/file) != expected:
            raise ValueError(f'Version mismatch: {file}')

def collect(partial=False):
    verify('evidence/frozen.sha256')
    verify('evidence/platform.sha256')
    pack = ROOT/'FirLane.zip'
    digest = sha(pack)
    with zipfile.ZipFile(pack) as z:
        assert z.testzip() is None
        meta = json.loads(z.read('winter.json'))
        assert meta['task']=='tree' and meta['mode']=='async' and meta['entry']=='agent.py:run'
        assert set(z.namelist()) == set(meta['files']) | {'winter.json'}
        for file, h in meta['files'].items():
            assert (ROOT/'proj'/file).read_bytes() == z.read(file)
            assert hashlib.sha256(z.read(file)).hexdigest()==h
    seeds = [int(s) for s in (ROOT/'holdout.txt').read_text().split()]
    assert len(set(seeds)) == len(seeds) == 8
    used = {int(f.name) for g in ['frames/[0-9]*', 'tests/*/[0-9]*'] for f in ROOT.glob(g) if f.name.isdigit()}
    assert used.isdisjoint(seeds)
    data=[]; states=Counter(); reasons=Counter()
    for seed in seeds:
        folder=ROOT/'runs'/f'final_{seed}'
        s=folder/'summary.json'; r=folder/'0/result.json'
        if partial and not s.exists():
            continue
        head=json.loads(s.read_bytes()); result=json.loads(r.read_bytes())
        assert head['task']=='tree' and head['backend']=='isaac' and head['ranked'] is False
        assert head['sha256']==digest and head['team']==meta['team'] and len(head['episodes'])==1
        ep,=head['episodes']
        assert all(result[k]==v for k,v in ep.items())
        assert result['seed']==seed and result['mode']=='tree' and result['maximum']==7
        assert len(result['counted'])==result['score'] and len(result['reasons'])==7
        assert sorted(result['counted'])==sorted(k for k,why in result['reasons'].items() if not why)
        assert json.loads((folder/'project'/'winter.json').read_text())==meta
        for name,h in meta['files'].items():
            assert sha(folder/'project'/name)==h
        cmds=result['commands']
        assert len(set(c['id'] for c in cmds))==len(cmds)
        stat=Counter(c['status'] for c in cmds)
        states.update(stat)
        for a in result['reasons'].values():reasons.update(a)
        row={k:v for k,v in result.items() if k not in ('commands','mode')}
        row.update(stop_s=round(result['stop_tick']*.008,3),commands=dict(stat),
                   evidence={str(x.relative_to(ROOT)):sha(x) for x in (s,r)})
        data.append(row)
        print('%7d   %d/%d   %6.2fs   %5.2f°   %s   %s   %s'%(seed,row['score'],row['maximum'],row['stop_s'],row['max_tree_tilt_deg'],row['status'],stat,','.join(row['counted'])))
    if not data:print('No completed official runs yet.');return
    scores=[x['score'] for x in data];n=len(scores);total=sum(scores); den=sum(x['maximum'] for x in data)
    times=[x['stop_s'] for x in data]
    stats=dict(episodes=n,points=total,possible=den,mean=total/n,median=median(scores),minimum=min(scores),maximum=max(scores),
               histogram=dict(sorted(Counter(scores).items())),completed=sum(x['success'] for x in data),
               falls=sum(x['tree_fell_s'] is not None for x in data),max_tilt_deg=max(x['max_tree_tilt_deg'] for x in data),
               stop_s=dict(mean=sum(times)/n,min=min(times),max=max(times)),status=dict(Counter(x['status'] for x in data)),
               commands=dict(states),reasons=dict(reasons))
    print(json.dumps(stats,ensure_ascii=False))
    if not partial:
        out=dict(backend='isaac',ranked=False,task=meta['task'],team=meta['team'],archive=pack.name,sha256=digest,limit_s=420,
                 score_radius_mm=150,center_height_mm=[0,120],dt_s=.008,holdout_sha256=sha(ROOT/'holdout.txt'),statistics=stats,episodes=data)
        (ROOT/'results.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    return stats,data

if __name__=='__main__':collect('--progress' in sys.argv)
