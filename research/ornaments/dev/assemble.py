"""Build the readable report directly from verified dispatch summaries and logs."""
from pathlib import Path
from statistics import median,mean
import hashlib,sys,csv,json,math,collections
import numpy as np
import audit

D=Path('report')

from series_ids import sets

def rows(name,base=False):
 series='release' if base is False else 'early' if base is True else base
 return list(csv.DictReader((sets[series].path/(name+'.csv')).open()))

def n(x,d=1):return ('%.*f'%(d,float(x))).replace('.',',')
def add(rs,k):return sum(int(r[k]) for r in rs)
def col(rs,k):return [float(r[k]) for r in rs]
def span(xs,d=1):return n(min(xs),d)+'–'+n(max(xs),d)
def mdtable(titles,body):
    row=lambda r:'| '+' | '.join(str(x) for x in r)+' |'
    return '\n'.join([row(titles),row(['---']+['---:']*(len(titles)-1))]+[row(r) for r in body])

def full_table(rs):
    head=('Сцена','Очки','Звезда','Шары','Время судьи, с','Финиш, с','p99, мс','Макс., мс','Просрочки','Блокировки')
    data=[]
    for r in rs:
        data.append([r['seed'],r['score']+'/'+r['maximum'],3*int(r['star']),r['balls']+'/'+r['total_balls'],n(r['score_time_s'],3),n(r['stop_s'],3),n(r['elapsed_p99_ms']),n(r['elapsed_max_ms']),r['missed'],r['blocked']])
    return mdtable(head,data)

def issues(rs):
    body=[]
    for r in rs:
        total=sum(int(r[f]) for f in ('front_slots','far_slots','excluded_slots'))
        body.append([r['seed'],r['no_lift'],r['no_joint'],r['interrupted'],int(r['front_slots'])+int(r['far_slots']),total,r['unwanted'],r['wire_contacts']])
    return mdtable(['Сцена','Без подъёма','Без контакта','С разрывом','В секторах поиска','Всего чашек','Нежелат.','Из них кабель'],body)

def timing(rs):
    data=[]
    for r in rs:
        ss=r['star_s']
        data.append([r['seed'],r['moves'],n(ss) if ss and r['star']=='1' else '—',n(r['arm_s']),n(r['longest_leg_s']),r['combined'],int(r['geometry_arm'])+int(r['geometry_jaw_at_arrival'])])
    return mdtable(['Сцена','Перемещения','До возврата после звезды, с','Рука, с','Длиннейшее, с','Совмещённые','Отказы Guard*'],data)

def checked(base):
    rs=rows('episodes',base); balls=rows('balls',base); moves=rows('carries',base)
    series='release' if base is False else 'early' if base is True else base
    prefix,seeds,_,source,archive=sets[series]
    sha=audit.verify(archive,source)
    assert [int(r['seed']) for r in rs]==list(seeds)
    for r in rs:
        run=Path(f"runs/{prefix}-{r['seed']}");a=json.loads((run/'summary.json').read_text());o=json.loads((run/'0/result.json').read_text());meta=json.loads((run/'0/manifest.json').read_text())
        assert a['sha256']==sha and a['backend']=='isaac' and a['ranked'] is False
        assert meta['cameras']==['wrist','shoulder_down','left','right'] and meta['camera_delay_ticks']==11
        assert o['score']==int(r['score'])==3*int(r['star'])+int(r['balls'])
        assert o['maximum']==int(r['maximum'])==int(r['total_balls'])+3
        assert o['status']==r['status'] and o['score_time_s']==float(r['score_time_s'])
        assert int(r['balls'])+sum(int(r[k]) for k in ('no_lift','no_joint','interrupted'))==int(r['total_balls'])
        assert int(r['balls'])==sum(x['seed']==r['seed'] and x['stage']=='counted' for x in balls)
    return rs,balls,moves,archive,sha

def intro(rs,balls,moves,archive,sha):
    count=len(rs); score=add(rs,'score'); mx=add(rs,'maximum'); nb=add(rs,'balls'); ns=add(rs,'star'); nt=len(balls); full=sum(r['outcome']=='complete' for r in rs)
    assert nt==add(rs,'total_balls')
    line='Все эпизоды завершены политикой.' if all(r['status']=='finished' for r in rs) else 'Статусы по эпизодам: '+', '.join(r['seed']+' — '+r['status'] for r in rs)+'.'
    peak=max(col(rs,'elapsed_max_ms'))
    return f'''# Fir · Игрушки на ёлку

**{score}/{mx} очков ({n(100*score/mx)}%)** на {count} новых сценах через штатный `service.dispatch` в Isaac Sim. Звезда: {ns}/{count}, шары: {nb}/{nt}. Полностью решено сцен: {full}/{count}. Средний балл — {n(score/count)}; среднее долей по сценам с одинаковым весом — {n(mean(100*int(r['score'])/int(r['maximum']) for r in rs))}%. Это симуляционная проверка, `ranked=false`. Оборудование не подключалось, Unreal не запускался.

**Сдача:** [ornaments.zip](ornaments.zip) · {archive.stat().st_size:,} байт · `winter-project-v2` · `ornaments` · `agent.py:policy` · CPU. В ZIP только 7 исходных модулей и `winter.json`. [Исходники](code/) · [Контрольная сумма](ornaments.zip.sha256).

SHA-256: `{sha}`

## Итоговая проверка архива

{full_table(rs)}

{line} Политика вызвана по расписанию до 15 Гц; наибольшая задержка ответа с учётом отклонённых вызовов — {n(peak,2)} мс при лимите 250 мс. По журналам: просрочек {add(rs,'missed')}, отклонённых решений {add(rs,'rejected')}, блокировок контроллера {add(rs,'blocked')}. В каждом файле `summary.json` проверен SHA-256 именно этого архива. Результаты всех эпизодов включены без выбора лучших попыток.

**Протокол.** Пять последовательных новых seed, по одному запуску, без предварительного просмотра и перезапуска неудач. На robot-lab один мой процесс Isaac за раз, с блокировкой в рабочем каталоге. Установленный профиль `ornaments-floor-v5`, 420 с модельного времени, четыре RGB-камеры 15 Гц с настроенной задержкой 11 тактов (88 мс), управление 125 Гц, физика и события судьи 500 Гц. Анализ `steps.jsonl` и истинных поз ниже выполнялся после прогонов вне политики.

**Что даёт очки.** Звезда — 3 очка за контакт с центральной вертикальной веткой, шар — 1 очко за контакт с любой подвешенной чашкой. При остановке судья фиксирует, какие предметы касаются своих опор. Чтобы получить очки, каждый из них должен сохранять контакт ещё 2 с без единого разрыва. Восстановление контакта в этом интервале уже не вернёт очко. Время судьи — начало последнего из засчитанных интервалов (при нуле — 420 с); финиш — `stop_tick / 125`, не длительность прогона на сервере. Приоритет у очков, затем меньшего времени. `finished` не означает полный балл.'''.replace(f'{archive.stat().st_size:,}', f'{archive.stat().st_size:,}'.replace(',',' '))

if __name__=='__main__':
 base=sys.argv[1] if len(sys.argv)>1 else 'release';data=checked(base);rs=data[0]
 print('verified',data[-1]);print(full_table(rs));print(issues(rs));print(timing(rs));print('intro length',len(intro(*data)))
