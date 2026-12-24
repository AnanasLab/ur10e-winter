"""Infer paired verification instants from commands/timestamps, NOT image scores.
Read completed episodes only. This is postprocessing, never policy input.
"""
from pathlib import Path
import sys, json, csv
from collections import Counter
import numpy as np
from hang import EAST
from motion import rest
from series_ids import by_prefix
from audit import write, load


def moments(prefix,seed,actions):
    p=Path(f'runs/{prefix}-{seed}')
    assert (p/'summary.json').is_file()
    r=load(p/'0/result.json'); goal=r['stop_tick']/125
    o=list(map(json.loads,(p/'0/decisions.jsonl').open()))
    def width(i):return (o[i].get('command') or {}).get('gripper_width',-1)
    def target(i):return (o[i].get('command') or {}).get('q_target',np.full(6,np.inf))
    def t(i):return o[i]['obs']['time']
    def frame(i):return t(i)-o[i]['obs']['image_age']
    def reach(i,q,w):
        obs=o[i]['obs']
        return max(abs(q-obs['q']))<.001 and max(map(abs,obs['dq']))<.002 and abs(w-obs['gripper_width'])<.0014
    def find(start,crit):return next(i for i in range(start,len(o)) if crit(i))
    def at(k,when):
        events=[tag for tick,tag,name in r['events_500hz'] if name==k and tick<=round(when*500)]
        return int(bool(events) and events[-1]=='joined')
    actions={round(float(v['opening_s'])*125):v['ball'] for v in actions if int(v['seed'])==seed and v['place']=='tree'}
    star=next((v['accepted'] for i,v in enumerate(o) if i and 'accepted'in v and width(i)==.067 and width(i-1)==0),None)
    if star is not None:actions[star]='star'
    for i,v in enumerate(o):
        if v.get('accepted') not in actions:continue
        k=actions[v['accepted']];w=width(i)
        state=dict(seed=seed,object=k,open_s=v['accepted']/125,pose='',arrive_s=None,frame1_s=None,frame2_s=None,
            read1_s=None,read2_s=None,at_frame1=None,at_frame2=None,at_read1=None,at_read2=None,
            at_stop=at(k,goal),counted=int(k in r['counted']),reconstructed=0)
        try:
            # go(): return to the designated rest pose, settle, hold the current jaw.
            a=find(i+1,lambda j:any(max(abs(target(j)-q))<.00001 for q in (rest,EAST)))
            q=rest if max(abs(target(a)-rest))<.00001 else EAST
            if not np.isclose(width(a),w,atol=.000001):raise ValueError('not the same opening on return')
            b=find(a+1,lambda j:reach(j,q,w))
            # verify(): waits with min capture across the four synchronous views.
            f=find(b,lambda j:frame(j)>=t(b)+.14)
            s=find(f,lambda j:frame(j)>=t(f)+.45)
            if not all('accepted' in o[j] and max(abs(target(j)-q))<.0011 and abs(width(j)-w)<.0015 for j in range(a,s)):
                raise ValueError('not a continuous verification hold')
            if max(abs(target(s)-q))>.00001 or width(s)!=.075:raise ValueError('missing final verification command')
            state.update(pose='rest' if q is rest else 'east',arrive_s=round(t(b),3),frame1_s=round(frame(f),3),frame2_s=round(frame(s),3),
              read1_s=round(t(f),3),read2_s=round(t(s),3),at_frame1=at(k,frame(f)),at_frame2=at(k,frame(s)),
              at_read1=at(k,t(f)),at_read2=at(k,t(s)),reconstructed=1)
        except (ValueError, StopIteration) as e:
            print('not identified',seed,k,state['open_s'],e)
        yield state


def extract(prefix,ids=None):
    series=by_prefix[prefix]
    if ids:
        from carries import measure
        actions=[v for i in ids for v in measure(i,prefix)[0]]
    else:actions=list(csv.DictReader((series.path/'carries.csv').open()))
    items=[x for seed in ids or series.seeds for x in moments(prefix,seed,actions)]
    if not ids and items:write(series.path/'after-release.csv',items)
    return items

if __name__=='__main__':
    prefix=sys.argv[1];ids=list(map(int,sys.argv[2:]));items=extract(prefix,ids)
    for r in items:
        if ids or not r['counted'] or not r['reconstructed']:print(*r.values())
    print('identified',sum(x['reconstructed'] for x in items),'of',len(items))
    print('exposure1/exposure2/read2/finish/credit',Counter(tuple(r[k] for k in ('at_frame1','at_frame2','at_read2','at_stop','counted')) for r in items))

def check_note(base=False):
    from assemble import rows, span, mdtable
    a=rows('after-release',base)
    complete=[r for r in a if int(r['reconstructed'])]
    both=[r for r in complete if r['at_frame1']==r['at_frame2']=='1']
    lost=[r for r in both if r['counted']=='0']
    gap=[float(r['frame2_s'])-float(r['frame1_s']) for r in complete]
    delay=span(gap,3) if max(gap)-min(gap)>.0009 else span(gap,3).split('–')[0]
    totals=[]
    for seed in sorted(set(r['seed'] for r in a)):
        group=[r for r in complete if r['seed']==seed]
        ok=[r for r in group if r['at_frame1']==r['at_frame2']=='1']
        totals.append((seed,len(group),len(ok),sum(r['at_stop']=='1' for r in group),sum(r['counted']=='1' for r in group)))
    table=mdtable(('Сцена','Пар кадров','Контакт в обоих','На финише','Зачёт после 2 с'),totals)
    return f'''**После отпускания.** По командам, состоянию покоя и `image_age` удалось восстановить время обоих контрольных кадров для {len(complete)} из {len(a)} установок звёзд и подач шаров к ёлке. Интервал между экспозициями — {delay} с. В {len(both)} случаях события судьи показывают контакт в оба момента. Из них без итогового зачёта: {len(lost)}. Самих изображений и численных оценок зрения в журналах диспетчера нет: это не оценка точности распознавания.

{table}

В таблице единица учёта — подача, включая звезду без множителя 3. Последние две колонки — состояние предмета в момент финиша и решение судьи по нему. [Моменты проверок](report/after-release.csv) восстановлены для открытий захвата звезды и для шаров после осмотра, если в момент команды открытия до ближайшего центра чашки от полюса было меньше 60 мм. Проверялось достижение позы обзора, затем наступление экспозиций с задержкой 0,14 с от остановки и 0,45 с от первого чтения. Финишный зачёт относится к предмету, а не обязательно к конкретной попытке.'''
