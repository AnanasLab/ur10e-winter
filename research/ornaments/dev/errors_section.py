"""All aggregate counts refer to the unchanged archive of a single series."""
from assemble import rows, span, timing, col, add, issues, n, checked
from collections import Counter
from statistics import median


def misses(rs,balls,moves):
    loss=sum(int(r['maximum'])-int(r['score']) for r in rs)
    star=3*(len(rs)-add(rs,'star'));nl=add(rs,'no_lift');nj=add(rs,'no_joint');ii=add(rs,'interrupted')
    assert loss==star+nl+nj+ii
    nb=sum(int(r['balls']) for r in rs)
    touched=sum(int(r['joins'])>0 for r in balls)
    contacts=add(rs,'unwanted'); wire=add(rs,'wire_contacts'); c=Counter()
    for r in rs:
        for entry in r['other_unwanted_pairs'].split(';'):
            if entry:
                pair,f=entry.split(':');c[pair]+=int(f)
    assert sum(c.values())+wire==contacts
    b=sum(int(d['pad_ticks'])==0 and d['stage']=='no_lift' for d in balls)
    f=sum(int(d['break_in_final_2s']) for d in balls)
    body=f'''## Где потеряны очки

**Из {loss} недобранных очков** на звезду приходится {star}, на шары без подтверждённого подъёма — {nl}, на поднятые без касания чашки — {nj}, на шары с прерванным контактом — {ii}. Чашки хотя бы раз коснулись {touched} шаров из {len(balls)}, до зачёта дошли {nb}. Число шаров с разрывом уже в двухсекундном окне проверки: {f}.

{issues(rs)}

Колонки потерь не пересекаются. Подъём — контакт с обеими накладками при высоте центра более чем на 50 мм выше стартовой, по отсчётам 125 Гц. Без подъёма — нет такого подтверждения и нет касания чашки; у {b} из этих {nl} шаров не было даже контакта с накладкой. Сюда входят пропуски обзора, отказы планировщика и нехватка времени. Точные причины не всегда различимы по журналу решений. «В секторах поиска» — сколько чашек исходно установлено на 12 из 16 рассматриваемых мест. Это верхняя оценка числа целей в этих секторах, не гарантия обнаружения или достижимости. Четыре из семи мест нижнего яруса не используются; для больших шаров есть дополнительные ограничения.

**Касания.** В журналах {contacts} записей с `allowed=false`, в том числе {wire} с кабелем. Это события, а не разные столкновения или штрафы. Не следует трактовать отсутствие блокировок как отсутствие касаний.'''
    if c:
        p,total=c.most_common(1)[0];body+=' Самая частая пара без кабеля: `'+p+'` — '+str(total)+'.'
    selected=[d for d in moves if int(d['still_pinched'])]
    if selected:
        shift=col(selected,'pole_delta_mm');angle=col(selected,'axis_delta_deg')
        body+=f'''

**Сдвиг в пальцах.** Для {len(selected)} открытий после осмотра, пока обе накладки ещё касались шара, медиана смещения полюса в системе инструмента — {n(median(shift),2)} мм, максимум — {n(max(shift),2)} мм. Максимальный поворот оси — {n(max(angle),2)}°. Сопоставлены последняя остановка в основной позе осмотра и такт принятия команды открытия. Сюда могут входить и возвраты на стол, но не срывы без команды открытия. Это движение предмета по журналу, не ошибка зрения.'''
    return body
