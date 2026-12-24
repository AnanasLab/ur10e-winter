"""Split logged arm travel at home-pose returns; classify intermediate transfers.
The paths are recorded in Isaac. No camera data or robot connection required.
"""
from pathlib import Path
import sys,json,csv
from collections import Counter
from statistics import median
import numpy as np
from hang import INSPECT
from dynamics import commands,collect
from series_ids import sets
from audit import write,load


def segment(i,table):
    p=Path(f'runs/proof-{i}')
    assert (p/'summary.json').exists()
    r=load(p/'0/result.json'); startpose=load(p/'0/manifest.json')
    diam={k['name']:round(k['size'][0]*1000) for k in startpose['objects'] if k['form']=='ornament'}
    pieces=list(commands(p))
    assert len(table)==len(pieces)
    # Use the actual time of release at the dispatcher, not the deciding tick.
    issued={x['tick']:x['accepted'] for x in map(json.loads,(p/'0/decisions.jsonl').open()) if 'accepted' in x}
    intervals=[]; begin=0
    for n,v in enumerate(pieces):
        if v['move'] and v['home'] and v['goal']>0:
            intervals.append((begin,n+1,True));begin=n+1
    if any(v['move'] for v in pieces[begin:]):intervals.append((begin,len(pieces),False))
    rows=[]
    for first,end,returned in intervals:
        a=pieces[first:end];b=table[first:end]
        for c,d in zip(a,b):assert abs(c['at_s']-float(d['at_s']))<1e-4
        arm=sum(float(d['joint_tcp_s']) for d in b)
        near=any(np.max(abs(c['dest']-INSPECT))<.001 for c in a)
        closing=[j for j,c in enumerate(a) if c['goal']==0 and not c['move'] and not c['home']]
        release=[j for j in range(1,len(a)) if a[j-1]['goal']==0 and a[j]['goal']>.02 and not a[j]['home']]
        assert len(closing)<=1 and len(release)<=1
        tick=issued[a[release[0]]['idx']] if release else None
        steps=sum(bool(v['move']) for v in a[closing[0]+1:release[0]]) if tick and closing else None
        if not first: tag='star'
        elif not returned: tag='cut'
        elif not closing: tag='survey'
        elif near: tag='inspect'
        elif steps==7: tag='relocate' # three lift sections plus four to the table
        else: tag='other'
        row=dict(seed=i,leg_first=first,leg_end=end-1,operation=tag,moves=sum(int(v['move']) for v in a),
                 closed_moves=steps,release_s=tick/125 if tick else None,release_grip=None,diameter_mm=None,
                 final_credit_item=None,joint_tcp_s=round(arm,4))
        rows.append(row)
    assert sum(z['moves'] for z in rows)==sum(int(c['moving']) for c in table)
    by_tick={round(v['release_s']*125):v for v in rows if v['release_s']}
    pads={'left_inner_finger_pad','right_inner_finger_pad'}
    for step in map(json.loads,(p/'0/steps.jsonl').open()):
        t=step['tick']
        if t not in by_tick:continue
        hits=Counter()
        for x,y in step['contacts']:
            if x in pads:hits[y]+=1
            if y in pads:hits[x]+=1
        labels=[x for x in hits if (x=='star' or x in diam) and hits[x]>=2]
        if len(labels)==1:
            k=labels[0];by_tick[t].update(release_grip=k,diameter_mm=diam.get(k),final_credit_item=int(k in r['counted']))
        del by_tick[t]
        if not by_tick:break
    assert not by_tick
    return rows


def costs(ids):
    series=sets['release']
    paths=collect('proof',ids) if ids else list(csv.DictReader((series.path/'paths.csv').open()))
    records=[v for i in ids or series.seeds for v in segment(i,[r for r in paths if int(r['seed'])==i])]
    for i in ids or series.seeds:
        print(i, ' / '.join('%s:%s@%.1f'%(v['operation'],v['release_grip'],v['joint_tcp_s']) for v in records if v['seed']==i))
    if not ids:write(series.path/'subcycles.csv',records)
    return records


def costs_note():
    from assemble import rows,col,n
    data=rows('subcycles');cost=sum(col(data,'joint_tcp_s'))
    moves=[v for v in data if v['operation']=='relocate']
    if not moves:return ''
    expense=col(moves,'joint_tcp_s'); checks=col([v for v in data if v['operation']=='inspect'],'joint_tcp_s')
    return f'''**Цена перекладки.** Число промежуточных переносов на стол для повторного захвата — {len(moves)}. Они заняли {n(sum(expense)/cost*100)}% общего расчётного времени движения. Медиана такой операции с возвращением в исходную позу — {n(median(expense))} с; для подхода к шару с подъёмом в позу осмотра, дальнейшим перемещением и возвратом — {n(median(checks))} с. Не включены время движения пальцев, наблюдения и планирование. Одна перекладка не гарантирует, что следующая попытка окажется успешной. Первыми на стенде имеет смысл проверять прямые захваты.

[Разметка перемещений](report/subcycles.csv): каждый участок заканчивается возвратом в исходную позу без удержания. `relocate` — между закрытием и открытием семь перемещений без позы осмотра, `inspect` — с позой осмотра, включая возвраты шара на стол. Время оценено тем же способом, что в таблице выше.'''

if __name__=='__main__':
    ids=list(map(int,sys.argv[1:]));costs(ids)
    if not ids:print(costs_note())
