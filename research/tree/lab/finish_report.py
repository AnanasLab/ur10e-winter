"""Prepare hand-off documents, without modifying participant code or running Isaac."""
from pathlib import Path
import json, csv, os, re, sys
import report,check_report
from collect import verify,sha,ROOT
from timing import intervals


def write_index(s,rows,pack):
    n=s['episodes']; results=' · '.join(str(x['score']) for x in rows)
    t=s['stop_s']; total=sum(s['commands'].values()); ok=s['commands'].get('succeeded',0)
    f=report.fmt
    digest=sha(pack)
    why=', '.join(f'`{key}`: {v}' for key,v in s['reasons'].items()) or 'нет'
    content=f'''# FirLane · UR10e Winter · Подарки под ёлку

**Для сдачи: [FirLane.zip](FirLane.zip)** · **[Отчёт с иллюстрациями](REPORT.html)** (один HTML, без сети) · [Текст с таблицами](REPORT.md)

Один и тот же ZIP проверен на {n} новых сценах через штатный `service.dispatch --backend isaac` в режиме `tree`. По одной попытке на сцену. Радиус **150 мм** от текущей оси, высота **0–120 мм**. Попытки не рейтинговые. Стенд и Unreal не запускались.

- **{s['points']}/{s['possible']}** подарков. Среднее **{f(s['mean'],2)}/7**, медиана {f(s['median'],1)}/7. Баллы в порядке `holdout.txt`: **{results}**.
- Падений {s['falls']}/{n}, пиковый наклон {f(s['max_tilt_deg'],2)}°. До остановки {f(t['min'],1)}–{f(t['max'],1)} с модельного времени из 420 с. Выполнено команд: {ok}/{total}. Причины незачёта по журналу — {why}.
- Два пальца с зазором 46 мм сдвигают подарки по столу к дуге 132 мм. После отхода агент повторно оценивает ось, положение подарка и изменения у соседей. Неясное место резервируется. Обнаруженный на столе срыв можно исправлять с другого направления.
- Основные трудности — перекрытие ветками, плотно занятые сектора, боковой уход и смещение подставки. Политика не измеряет усилие во время толчка. Это **не допуск к работе на оборудовании**.

## Что где лежит

- `proj/`: три исходных модуля участника. `agent.py` — выбор очереди и цикл наблюдения, `motion.py` — траектории, кинематика и проверка зазоров, `vision.py` — проекция RGB и повторное обнаружение. Веса и отдельная установка не нужны.
- [results.csv](results.csv) и [results.json](results.json) — итог по всем сценам; [интервалы команд](evidence/commands.csv) — данные из журналов и предполагаемые этапы. `runs/final_<seed>/0/result.json`, `summary.json` рядом с `0/` — оригиналы судьи; `runs/final.log` — порядок запусков. В `evidence/frozen.sha256` зафиксированы архив и список сцен, в `evidence/platform.sha256` — версия судьи.
- В `evidence/` есть также отдельные контрольные измерения и иллюстрации Isaac, **не** кадры итоговой серии. Папки `lab/`, `archive/`, `tests/`, `frames/`, `packages/` и прочие файлы `runs/` — рабочие материалы, **не отправлять вместе с ZIP**. Отладочные версии не предназначены для сдачи.

## Сверка на robot-lab без запуска симулятора

```bash
cd ~/winter-agents/tree
sha256sum --quiet -c SHA256SUMS
sha256sum -c evidence/platform.sha256
lab/cpu lab/collect.py --progress
lab/cpu lab/check_report.py
```

Сборка и повтор одной сцены в Isaac описаны в конце отчёта. В `SHA256SUMS` перечислены итоговые файлы, материалы отчёта и результаты штатного судьи; не включены промежуточные эксперименты. SHA-256 исходного ZIP: `{digest}`.
'''
    return content


def main():
    verify('evidence/frozen.sha256');verify('evidence/platform.sha256')
    seeds=[int(x) for x in (ROOT/'holdout.txt').read_text().split()]
    log=(ROOT/'runs/final.log').read_text()
    seq=re.findall(r'^(START|DONE) final (\d+) ',log,re.M)
    assert seq==[(k,str(i))for i in seeds for k in ('START','DONE')], 'The holdout is not finished'
    assert {x.name for x in (ROOT/'runs').glob('final_*') if x.is_dir()}=={f'final_{s}' for s in seeds}
    official=[json.loads(line) for line in log.splitlines() if line.startswith('{"seed":')]
    assert len(official)==len(seeds)==8
    for s,record in zip(seeds,official):
        summary=json.loads((ROOT/f'runs/final_{s}/summary.json').read_text())
        assert summary['episodes']==[record]
    report.main();check_report.check()
    output=json.loads((ROOT/'results.json').read_text());stats=output['statistics']
    index=write_index(stats,output['episodes'],ROOT/'FirLane.zip')
    (ROOT/'README.md').write_text(index)
    files=['FirLane.zip','README.md','REPORT.html','REPORT.md','results.csv','results.json','holdout.txt','runs/final.log','sim']
    files+=['lab/'+x for x in ('official','checkzip','pack','cpu','finish_report.py','report.py','paper.py','timing.py','collect.py','check_report.py','retention.py','measurement.py','calibration.py','validate.py','feedback.py','exposure.py','gallery.py','plot.py')]
    for pat in ('proj/*.py','evidence/*','runs/final_*/summary.json','runs/final_*/0/result.json','runs/final_*/project/*'):
        files.extend(str(x.relative_to(ROOT))for x in ROOT.glob(pat)if x.is_file())
    checks=''.join(sha(ROOT/f)+'  '+f+'\n'for f in sorted(set(files)))
    (ROOT/'SHA256SUMS').write_text(checks);verify('SHA256SUMS')
    print('SHA256SUMS:',len(checks.splitlines()),'files.')
    print(json.dumps(stats,ensure_ascii=False))

if __name__=='__main__':main()
