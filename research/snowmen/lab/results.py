"""Read service.dispatch outputs and audit the archive that was actually used."""
from pathlib import Path
import sys, os, hashlib, json
from collections import Counter
s = Path(os.environ['S'])
for arg in sys.argv[1:]:
    p = s / 'runs' / arg
    sha,archive=(p/'submission.sha256').read_text().split()
    assert hashlib.sha256((s/archive).read_bytes()).hexdigest() == sha
    print(archive,sha)
    results=[]
    for key in sorted((p).glob('*/summary.json'),key=lambda f:f.stat().st_mtime):
        x=json.loads(key.read_text()); d=json.loads((key.parent/'0/result.json').read_text())
        assert x['sha256']==sha and x['backend']=='isaac' and not x['ranked'] and x['task']=='snowmen'
        e=x['episodes'][0];assert all(e[k]==d[k] for k in ('seed','score','maximum','stop_tick','status'))
        assert d['seed']==int(key.parent.name) and d['score']==len(d['counted'])
        c=Counter(row['status'] for row in d['commands']);r=Counter(row['reason'] for row in d['commands']);h=d['events_500hz']
        lost=set(k for t,e,k in h if e=='joined')-set(d['counted'])
        print('%s %s %s/%s scoreT %.3f stop %.3f aligned %s cmd %s contact %s lost %s reasons %s' % (d['seed'],d['status'],d['score'],d['maximum'],d['score_time_s'],.008*d['stop_tick'],len(d['aligned']),dict(c),r['contact'],sorted(lost),d['reasons']))
        for row in d['commands']:
            if row['status']!='succeeded': print('  ',row['status'],row['reason'])
        results.append(d)
    print('Total',len(results),'episodes',sum(d['score'] for d in results),'/',sum(d['maximum'] for d in results),'full',sum(d['success'] for d in results))
