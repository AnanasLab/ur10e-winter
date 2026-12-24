"""Quantise the stationary measured grasp width at the lift decision, offline."""
from pathlib import Path
import sys
import numpy as np
from margins import gaps,pos
from audit import write
from approach import measure
from assemble import rows, span,col,n,add


def report(data):
    rv=[]
    for r in data:
        d=int(r['d_mm']);read=float(r['width_mm']);reg=pos(read/1000); width=float(gaps[reg])*1.e3
        def match(x):return round((x+1.1)/5)*5==d and abs(x+1.1-d)<1.9
        good=np.flatnonzero(abs(gaps*1000+1.1-d)<1.9)
        rv.append(dict(seed=r['seed'],ball=r['ball'],closing=r['close_s'],diameter=d,width=read,pos=reg,
                       est_width=round(width,4),delta=round(width-read,4),bias_mm=round(width+1.1-d,4),
                       first_pos=int(good[0]),last_pos=int(good[-1]),match_orig=int(match(read)),match_reg=int(match(width))))
    return rv


def describe(records=None):
    if records is None:records=rows('encoder')
    err=col(records,'delta'); dev=col(records,'bias_mm')
    counts=[int(np.sum(abs(gaps*1000+1.1-d)<1.9)) for d in range(45,96,5)]
    return f'''**Обратная связь пальцев.** В {len(records)} захватах с известным диаметром число верных оценок размера до округления раскрытия — {add(records,'match_orig')}, после округления до ближайшего POS — {add(records,'match_reg')}. Максимальное изменение показания при округлении — {n(max(map(abs,err)),2)} мм. С поправкой на сжатие 1,1 мм ошибка диаметра до выбора ближайшего размера лежит в пределах от {n(min(dev),2)} до {n(max(dev),2)} мм. [По отдельным захватам](report/encoder.csv). Для диаметров от 45 до 95 мм полоса допуска ±1,9 мм содержит всего {span(counts,0)} значений POS. Это тест квантования модели, не измерение на стенде. Систематическая ошибка нуля или иное сжатие накладок могут дать другую оценку.'''

if __name__=='__main__':
    ids=list(map(int,sys.argv[1:])); data=[a for i in ids for a in measure(i)] if ids else rows('approach')
    out=report(data); print(describe(out))
    if not ids:write(Path('report/encoder.csv'),out)
