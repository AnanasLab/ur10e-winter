"""Same team archive, motion while a command is late, and physical adapter preparation."""
from pathlib import Path
import json,sys,numpy as np
from sdk import specification,samples
d=Path(sys.argv[1])
virt=json.loads((d/'stream/ursim/summary.json').read_text())
sim=json.loads((d/'isaac-stream/summary.json').read_text())
assert virt['sha256']==sim['sha256'] and not virt['ranked'] and not sim['ranked']
log=[json.loads(line) for line in (d/'stream/ursim/events.jsonl').read_text().splitlines()]
start=next(x for x in log if x['event']=='start')
home=specification()['home']
np.testing.assert_allclose(start['q'],home,atol=.002)
sql=d/'isaac-stream/0/session/0001.sqlite'
rows=list(samples(sql,'action'))
timeline=list(samples(sql,'state'))
res=next(samples(sql,'result'))
assert res['status']=='finished' and virt['termination']=='finished'
assert res['diagnostics']['missed_deadlines']==virt['missed_deadlines']==1
assert len([x for x in rows if x.get('reason')=='late' and x['command']=={'finish':True}])==1
assert any(x['v'][5]>.08 for x in timeline) and any(x['v'][5]<-.08 for x in timeline)
np.testing.assert_allclose(timeline[-1]['q'][5],home[5]-.030,atol=.002)
print('Late finish, reversal, shared digest, no scoring on stand OK',sim['sha256'])
print('Start',np.rad2deg(start['q']),'Isaac decisions',len(rows))
