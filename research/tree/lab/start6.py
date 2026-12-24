from pathlib import Path
T=Path(__file__).resolve().parents[1]
v5=T/'archive/fast5';v6=T/'archive/v6';v6.mkdir(exist_ok=True)
for f in v5.glob('*.py'):
    s=f.read_text()
    if f.name=='agent.py':
        s=s.replace('[.648,.266]-.025','[.634,.254]-.031').replace('start>ext+.004','start>ext+.014')
        s=s.replace('def chain():','def chain(it):').replace('        m,n=np.nonzero(good','        if it>=94:return saved\n        m,n=np.nonzero(good').replace('if len(gifts)<3:return saved','if len(gifts)<3 or it>=80:return saved').replace('for _ in range(85):\n        order=chain()','for attempt in range(110):\n        order=chain(attempt)')
    (v6/f.name).write_text(s)
