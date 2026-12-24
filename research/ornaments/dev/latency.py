"""Observation age and response lag, from completed on-server dispatch logs only."""
from pathlib import Path
import sys, json
import numpy as np
from audit import load, write
from series_ids import by_prefix


def observations(prefix,i):
    p=Path(f'runs/{prefix}-{i}/0')
    assert (p.parent/'summary.json').is_file()
    m=load(p/'manifest.json'); r=load(p/'result.json'); hz=m['hz']
    assert m['seed']==r['seed']==i and hz==125
    result=[]
    for row in map(json.loads,(p/'decisions.jsonl').open()):
        if 'accepted' not in row:continue
        age=row['obs']['image_age']; lag=(row['accepted']-row['tick'])/hz
        assert abs(row['tick']/hz-row['obs']['time'])<.00001 and row['accepted']==row['arrival']
        assert age+1e-8>=m['camera_delay_ticks']/hz
        assert lag+1e-8>=row['elapsed_s']+m['command_delay']
        result.append((age,row['elapsed_s'],lag,age+lag))
    return np.array(result)*1e3


def stats(seed,m):
    assert len(m)>0
    data=dict(seed=seed,accepted=len(m))
    for key,vals in zip(('input_age','compute','latency','accepted_age'),m.T):
        for quantile,v in zip(('min','p50','p95','p99','max'),np.percentile(vals,[0,50,95,99,100])):
            data[key+'_'+quantile+'_ms']=round(float(v),3)
    return data


def collect(prefix,ids=None):
    series=by_prefix[prefix]
    result=[];segments=[]
    for i in ids or series.seeds:
        m=observations(prefix,i);segments.append(m);result.append(stats(i,m))
    result.append(stats('all',np.concatenate(segments)))
    if not ids:write(series.path/'latency.csv',result)
    return result

if __name__=='__main__':
    rows=collect(sys.argv[1],list(map(int,sys.argv[2:])))
    for r in rows:print(*(r[k] for k in ('seed','accepted','input_age_min_ms','input_age_p50_ms','input_age_max_ms','compute_p99_ms','latency_p50_ms','accepted_age_p50_ms','accepted_age_p99_ms','accepted_age_max_ms')))

def age_note(base=False):
    from assemble import rows, n
    timing=rows('latency',base); q=timing[-1]
    assert q['seed']=='all' and int(q['accepted'])==sum(int(k['accepted']) for k in timing[:-1])
    v=lambda key:n(q[key+'_ms'],0)
    return f'''**Возраст изображения.** Заданные 88 мс — минимальная задержка выдачи, а не фактический возраст кадра. Для {q['accepted']} принятых ответов при вызове `policy` кадр был снят {v('input_age_min')}–{v('input_age_max')} мс назад (медиана {v('input_age_p50')} мс). К такту принятия команды тот же кадр имел медианный возраст {v('accepted_age_p50')} мс, p99 — {v('accepted_age_p99')} мс. Это `image_age + (accepted − tick)/125`. Алгоритм может использовать и более старые наблюдения, например историю качения. Поэтому он заново запрашивает кадры после остановки. [Задержки по эпизодам](report/latency.csv).'''
