"""Check sensitivity to the width supplied for recorded arm legs; no commands sent."""
from pathlib import Path
import json,sys
from collections import Counter
from dynamics import commands
from audit import write
from sorbonne_control.control import Guard, target
from margins import feedback,gaps
from series_ids import sets

def run(ids):
    g=Guard(stand_margin=.005,self_margin=.007)
    h=Guard(stand_margin=.0055,self_margin=.0075)
    for i in ids:
        folder=Path(f'runs/proof-{i}')
        assert (folder/'summary.json').exists()
        widths={v['tick']:v['obs']['gripper_width'] for v in map(json.loads,(folder/'0/decisions.jsonl').open()) if 'accepted' in v}
        for k,r in enumerate(commands(folder)):
            if not r['move']:continue
            j=r['gap'];w=max(0.,min(.14,widths[r['idx']]))
            x,y=r['q'],r['dest']
            raw=lambda checker,v:checker.path(target(x,v),target(y,v))
            reg=lambda checker,m:checker.path(feedback(x,m),feedback(y,m))
            assert 0<=j<=255
            yield dict(seed=i,leg=k,at_s=r['at_s'],width_mm=round(w*1000,4),pos=j,pos_mm=round(gaps[j]*1e3,4),
                    stand_cont=raw(g,w),stand_pos=reg(g,j),stand_pos_less=reg(g,max(j-1,0)),stand_pos_more=reg(g,min(j+1,255)),
                    larger_cont=raw(h,w),larger_pos=reg(h,j))
    h.close();g.close()

def note(data=None):
    from assemble import rows,add
    if data is None:data=rows('sensitivity')
    count=lambda f:sum(bool(r[f]) for r in data)
    changed=sum(bool(r['stand_pos_less'] or r['stand_pos_more']) for r in data)
    q=next(r for r in data if int(r['seed'])==763 and int(r['leg'])==117)
    assert q['larger_cont']==q['larger_pos']=='resolution' and not q['stand_cont'] and not q['stand_pos']
    return f'''**Запас при сжатии накладок.** Повторная проверка {len(data)} перемещений руки с раскрытием из наблюдения вместо номинального размера дала при зазорах 5 и 7 мм {count('stand_cont')} отказов с непрерывной шириной, {count('stand_pos')} при ближайшем POS. При сдвиге POS на один шаг в любую сторону число участков с хотя бы одним отказом — {changed}. С дополнительным запасом 0,5 мм, заложенным планировщиком, число отказов для той же измеренной ширины — {count('larger_cont')}, при ближайшем POS — {count('larger_pos')}.

Пример: на 763 в 106,472 с переход в позу осмотра проходит с расчётным диаметром 65 мм. При показании 63,90 мм и при POS 127 строгая проверка 5,5 и 7,5 мм возвращает `resolution` — путь не подтверждён, но это не регистрация столкновения. Именно поэтому, помимо проверки перед захватом, при переносе нужно проверять запас на фактическом раскрытии с грузом. [По участкам](report/sensitivity.csv). Это анализ записанных суставных целей, не испытание аппаратуры.'''

if __name__=='__main__':
    ids=list(map(int,sys.argv[1:]));data=list(run(ids or sets['release'].seeds))
    print(len(data),[(k,Counter(r[k] for r in data if r[k])) for k in list(data[0])[6:]])
    if not ids:
        from assemble import rows,add
        assert len(data)==add(rows('episodes'),'moves') and sum(bool(r['larger_cont']) for r in data)==add(rows('episodes'),'geometry_arm')
        out={(r['seed'],r['leg']):r['arm_issue'] for r in rows('paths') if r['moving']=='1'}
        assert all(out[str(r['seed']),str(r['leg'])]==r['stand_pos'] for r in data)
        write(Path('report/sensitivity.csv'),data)
    if not ids or 763 in ids:print(note(data))
