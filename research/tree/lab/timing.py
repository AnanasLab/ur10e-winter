"""Summarize official command intervals. No controller, images or privileged data."""
from pathlib import Path
import csv,json
ROOT=Path(__file__).resolve().parents[1]


def intervals(seed):
    result=json.loads((ROOT/f'runs/final_{seed}/0/result.json').read_text())
    last=0.; records=[]
    for i,cmd in enumerate(result['commands']):
        start=cmd['start']; end=cmd.get('end',start)
        assert last<=start<=end<=result['stop_tick']*.008+1e-8
        if cmd['status']=='succeeded' and 'ticks'in cmd:
            assert cmd['progress']==1 and abs((end-start)/.008 - cmd['ticks'])<1e-6
        records.append(dict(seed=seed,order=i+1,id=cmd['id'],status=cmd['status'],reason=cmd.get('reason',''),
                  start_s=round(start,3),end_s=round(end,3),duration_s=round(end-start,3),
                  interval_before_s=round(start-last,3),ticks=cmd.get('ticks',''),inferred_step=''))
        last=end
    # The only non-trajectory command is target(WIDTH), then our move to the left view
    # (1129 ticks plus a rest tick). A single 1713+1 tick transition joins the views.
    # Decline to label ambiguous or incomplete sequences, including any rejection.
    ticks=[x['ticks']for x in records]
    if len(ticks)>=3 and ticks[:2]==['',1130] and ticks.count(1714)==1 and all(
          x['status']=='succeeded'for x in records) and all(t==1714 or t>1714 for t in ticks[2:]):
        change=ticks.index(1714)
        for i,x in enumerate(records):
            x['inferred_step']=('open' if i==0 else 'view_left' if i==1 else 'view_right' if i==change else
                                'push_left' if i<change else 'push_right')
    return records


def export(rows, preview):
    records=[];steps=[]
    for r in rows:
        seed=r['seed']; commands=intervals(seed); records.extend(commands)
        steps.append(dict(seed=seed,score=r['score'],maximum=r['maximum'],status=r['status'],outcome=r['outcome'],
              simulated_stop_s=r['stop_s'],max_tree_tilt_deg=round(r['max_tree_tilt_deg'],6),tree_fell_s=r['tree_fell_s'],
              succeeded=r['commands'].get('succeeded',0),commands=len(commands),
              inferred_pushes=sum(c['inferred_step'].startswith('push')for c in commands)if commands and commands[0]['inferred_step']else '',
              counted=' '.join(r['counted']),**{f'gift{i}':' '.join(r['reasons'][f'gift{i}']) or 'counted'for i in range(1,8)}))
    if not preview:
        for path,lines in [('results.csv',steps),('evidence/commands.csv',records)]:
            with (ROOT/path).open('w',newline='')as f:
                writer=csv.DictWriter(f,fieldnames=lines[0].keys());writer.writeheader();writer.writerows(lines)
    return steps,records
