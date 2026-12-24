"""Offline diagnostic on completed Isaac recordings: was the sphere stationary?
This is not a replay of the policy or a measure of vision accuracy. Use positions
sampled at potential image times, never assume that the views saw this sphere.
"""
from pathlib import Path
import sys, json
from statistics import median
import numpy as np
from dynamics import commands
from motion import INV
from series_ids import sets
from audit import write, load
from carries import PADS


def measure(i):
    p=Path(f'runs/proof-{i}'); assert (p/'summary.json').exists()
    m=load(p/'0/manifest.json'); r=load(p/'0/result.json')
    diam={k['name']:round(k['size'][0]*1000) for k in m['objects'] if k['form']=='ornament'}
    # Pick = four approach poses, then close; use the last decision before
    # the arm starts that approach. Exclude the differently shaped star.
    cc=list(commands(p))
    dec={x['tick']:x for x in map(json.loads,(p/'0/decisions.jsonl').open()) if 'accepted' in x}
    near={}; times=set(); new=[]
    for j,u in enumerate(cc):
        if u['goal'] or u['move'] or u['home'] or j<5 or j+1>=len(cc): continue
        if not (cc[j-4]['move'] and not cc[j-5]['move'] and cc[j-5]['home']):continue
        assert all(q['move'] and not q['home'] for q in cc[j-4:j])
        frame=dec[cc[j-4]['idx']]
        at=round((frame['obs']['time']-frame['obs']['image_age'])*125)
        last=dec[u['idx']]['accepted']
        begin=dec[cc[j+1]['idx']]['accepted']
        history=list(range(at-360,at+1,36))
        assert min(history)>0 and history[-1]==at and at<last<begin
        times.update(history+[last,begin]); new.append((history,last,begin))
    if not new:return
    for s in map(json.loads,(p/'0/steps.jsonl').open()):
        if s['tick'] in times:near[s['tick']]=s
        if len(near)==len(times):break
    def pads(t):
        ps={k:set() for k in diam}
        for a,b in near[t]['contacts']:
            if a in ps and b in PADS:ps[a].add(b)
            if b in ps and a in PADS:ps[b].add(a)
        return ps
    for history,close,lift in new:
        contact=[k for k,hits in pads(lift).items() if hits==PADS]
        if len(contact)!=1:continue
        k=contact[0]
        def center(t):return 1000*(INV@near[t]['objects'][k]['pose'])[:3,3]
        h=np.array([center(t) for t in history]); cur=center(close)
        offset=lambda x:round(float(np.linalg.norm((x-cur)[:2])),3)
        mid=np.median(h,axis=0); mid[0]=(max(h[:,0])+min(h[:,0]))*.5
        yield dict(seed=i,ball=k,d_mm=diam[k],image_s=history[-1]/125,close_s=close/125,dt_s=(close-history[-1])/125,
            on_table=int(max(abs(h[:,2]-diam[k]/2))<4 and abs(cur[2]-diam[k]/2)<4),
            touched_at_close=int(bool(pads(close)[k])),span_x_mm=round(np.ptp(h[:,0]),3),
            err_last_mm=offset(h[-1]),err_mid_mm=offset(mid),width_mm=round(1000*near[lift]['width_m'],3),
            scored=int(k in r['counted']))


def note(data=None):
    from assemble import rows,col,n,span
    if data is None:data=rows('approach')
    pairs=[s for s in data if int(s['on_table']) and not int(s['touched_at_close'])]
    if not pairs:return ''
    a=col(pairs,'err_last_mm');b=col(pairs,'err_mid_mm');times=col(pairs,'dt_s')
    return f'''**Качение во время подхода.** По положениям из журналов Isaac для {len(pairs)} закрытий на столе от снимка, доступного при начале подхода, до команды закрытия прошло {span(times,2)} с. Медианное расстояние по столу от положения в момент снимка до центра в момент начала закрытия — {n(median(a),2)} мм. Для середины размаха X и медианы Y за предшествующие 2,88 с — {n(median(b),2)} мм. Середина ближе в {sum(y<x for x,y in zip(a,b))} из {len(pairs)} случаев. Для последней позиции и середины соответственно 90-й процентиль ошибок составил {n(np.percentile(a,90),2)} и {n(np.percentile(b,90),2)} мм, максимумы — {n(max(a),2)} и {n(max(b),2)} мм.

[Проверка по записанным позам](report/approach.csv) — 11 отсчётов через 288 мс. Это сравнение двух оценок по истинным координатам, а не воспроизведение зрения. Исключены захваты без однозначного контакта шара с обеими накладками к началу подъёма, с касанием шарика в момент команды закрытия или с отклонением высоты центра от радиуса на 4 мм и больше в выборке. У одного шара может быть два захвата. Данные не позволяют вывести вероятность успеха по всем попыткам.'''

if __name__=='__main__':
    ids=list(map(int,sys.argv[1:])); data=[a for i in ids or sets['release'].seeds for a in measure(i)]
    print(note(data)); print('all',len(data),'on table',sum(d['on_table'] for d in data),'touched',sum(d['touched_at_close'] for d in data))
    if not ids:write(Path('report/approach.csv'),data)
