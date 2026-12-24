import shutil
from pathlib import Path
D=Path('dev/fir_ready')
shutil.copytree('dev/fir_sync',D,dirs_exist_ok=True)
f=D/'agent.py';s=f.read_text();i=s.index('            # Untouched star');j=s.index('            for i, (q, width)',i);k=s.index('        for _ in range(13)',j)
s=s[:i]+'''            # No safe path for the star. Even a remote ball grasp can
            # sweep the standing star with the forearm or cable.
            return
'''+''.join(line[4:] for line in s[j:k].splitlines(True))+s[k:]
s=s.replace('self.side = self.rear = None','self.side = None').replace('stations(p, near, plan, self.rear)','stations(p, near, plan)')
for n in [12,16]:s=s.replace(' '*n+'if self.rear is not None and p[1] < self.rear:\n'+' '*(n+4)+'continue\n','')
assert 'self.rear' not in s;f.write_text(s)
f=D/'hang.py';s=f.read_text().replace('def stations(p, others, plan, rear=None):','def stations(p, others, plan):').replace('        if rear is not None and q[1] < rear:\n            continue\n','');f.write_text(s)
for p in D.glob('*.py'):compile(p.read_text(),str(p),'exec')
f=Path('dev/sync_test.py');s=f.read_text().replace('bot.rear is not None','bot.phase=="observe" and not tested').replace('arg,\'rear\',bot.rear,','arg,\'rear\',None if tested else \'none\',');assert 'bot.rear' not in s
Path('dev/recheck.py').write_text(s)
