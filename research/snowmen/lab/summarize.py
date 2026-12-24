from pathlib import Path
import sys,json,re,os
from collections import Counter
s=Path(os.environ['S'])
for arg in sys.argv[1:]:
 lines=(s/'runs'/f'{arg}.log').read_text().splitlines();stat=Counter(); print(arg)
 for l in lines:
    if l.startswith('SCENE '):i=l.split()[1];n=l.count('base');cnt=Counter();history=[];t=wall=0
    elif l.startswith('debug ') and 'reject' not in l:
        t,wall=map(float,l.split()[1:3]);continue
    elif l.startswith('move '):
        a,kind=l.split('(')[0].split();f=kind[0].upper() if kind!='hat' else 'H';cnt[f]+=1
        pr=l.split('θ')[1].split(' ')[0];post=l.split('θ')[2].split(' ')[0]
        if pr=='0':history.append(f+('>' if float(l.split('] θ')[1].split()[-1].strip('['))<60 else '='))
        else:history.append(f+pr+'-'+post)
    elif l.startswith('no grip') or l.startswith('not seated'):history[-1]+='!';cnt['fail']+=1
    elif l.startswith('stage '):history[-1]+= ('+' if 'θ0 ' in l else '.')
    elif l.startswith('confirmed'):history.append('✓');cnt['done']+=1
    elif l.startswith('stop ') or l.startswith('rejected '):history.append('X')
    elif l.startswith('RESULT '):
       score=int(re.search(r"'score': (\d+)",l)[1]);stat['score']+=score;stat['n']+=n;stat.update(cnt);print('%4s: %d/%d %5.1fs (%5.1f) '%(i,score,n,t,wall),' '.join(history));history=[]
 if history:print('%4s: ?/%d %5.1fs (%5.1f) '%(i,n,t,wall),' '.join(history))
 print(dict(stat))
