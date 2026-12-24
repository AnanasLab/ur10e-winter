"""Issue the short hand-off guide and a hash list after the final audit."""
from pathlib import Path
import sys,json
from audit import S,OUT,read,sha
from release import collect
from report import dec,pct

def intro(a):
    ds=a['results'];n=len(ds);ms,rels=collect(a)
    t=lambda k:sum(r[k] for r in ds)
    full=sum(x['score']==x['maximum'] for x in ds)
    score=t('score');maximum=t('maximum')
    results=[f"| {r['seed']} | {r['score']}/{r['maximum']} | {dec(r['score_time_s'])} | {r['aligned']}/{r['score']} | {r['succeeded']}/{r['commands']} |" for r in ds]
    m=min(x['continued_after_retreat_s'] for x in rels)
    missed='; '.join(f"№ {r['seed']} — "+', '.join(b+': '+','.join(why) for b,why in r['reasons'].items()) for r in ds if r['reasons'])
    note='Нет зачёта: '+missed+'.' if missed else 'В этих сценах судья засчитал все основания.'
    return f'''# Снеговики · UR10e Winter

**Для сдачи: [Snowmen.zip](Snowmen.zip)** · проект `snowmen` · `agent.py:run` · `winter-project-v2`. Внутри только проект участника; дополнительные файлы не требуются. Манифест создаётся штатным упаковщиком платформы.

SHA-256: `{a['sha256']}`

**Отчёт:** [REPORT.html](REPORT.html) — автономный HTML с графиком и снимками, можно открыть отдельно в браузере. [REPORT.md](REPORT.md) — тот же материал с иллюстрациями из [evidence/](evidence/).

## Результат именно этого архива

**{score}/{maximum} фигур ({pct(score,maximum)}), полных раскладок {full}/{n}.** На robot-lab через `service.dispatch`, `--backend isaac --limit 420`. Независимая серия заранее выбранных номеров, по одной новой раскладке на 1–5 наборов, без выбора лучшего дубля. Времена в симуляции, `ranked=false`. Ни к руке, ни к камерам стенда подключения не было. Unreal не проверялся.

| Сцена | Зачёт | Время последней непрерывной сборки, с | Выравнивание | Команды OK |
| --- | ---: | ---: | ---: | ---: |
'''+ '\n'.join(results)+f'''

{note} `incomplete` означает отсутствие цепочки из трёх деталей с обоими соединениями. На № 208 после четвёртой сборки было ещё семь циклов. Последний отвод завершился на 393,920 с, когда политика уже не начинает новый цикл. Ни одна из собранных фигур не потеряна к финишу. Направление лица и снежинки в пределах 20° относительно пуговиц у {t('aligned')} из {score} зачтённых фигур; это отдельный показатель.

Сопоставлены с завершением отвода руки {len(rels)} из {score} фигур. Минимальный интервал непрерывной сборки после полного отвода — {dec(m)} с, включая 2 с судейской выдержки. За успех отвечают контакт и вход шипов, а не только факт выполнения команды. [Все результаты](evidence/results.csv) · [Интервалы](evidence/release.csv) · [События](evidence/timeline.svg).

## Что делает политика

Четыре калиброванных RGB-вида → подгонка формы Guide и оси → проверка пути и зазора → захват с контролем раскрытия → переворот или посадка → отвод → два согласованных измерения высоты и положения. После отказа заново оценивается стол. Спорные сборки защищаются от повторной вставки, но уже упавшие фигуры автоматически не разбираются. Основные сложности — округлые головы откатываются, а в тесных группах контуры сливаются.

- `project/agent.py` — точка входа и обратная связь; `vision.py` — зрение; `plan.py` — выбор захвата, перенос и проверка препятствий; `arm.py` — кинематика и время движения.
- `guide.npz` и `rest.npz` — формы и возможные опоры без раскладок. Координаты из симулятора и состояние судьи политика не читает.
- Перед переносом на физический стенд обязательны проверка допусков шипов и отверстий после печати, калибровки, динамики, торможения и кабеля. По умолчанию профиль Isaac. Это не готовый допуск к реальному запуску.

## Проверка и повтор только в Isaac

```bash
cd /home/robot/winter-agents/snowmen
./verify                       # только файлы, без симулятора
# При необходимости — один новый штатный запуск. Используйте свободное имя.
./bench-zip Snowmen "check-$(date -u +%Y%m%d-%H%M%S)" 301
```

Сценарий `bench-zip` вызывает штатный диспетчер по очереди под `sim.lock`. Проверяемая версия платформы: `/home/robot/sorbonne-sim/winter-20261216`. Протоколы итогового архива: `runs/submission/<seed>/summary.json` и `runs/submission/<seed>/0/result.json`. Результаты других версий и отладка не включены в счёт. Команды упаковки и воспроизведения приведены в конце отчёта. Папки `lab/`, `runs/`, `versions/` — материалы экспериментов, не часть сдачи.
'''


def checksum(a):
    names='''Snowmen.zip Snowmen.zip.sha256 README.md REPORT.md REPORT.html verify sim bench-zip pack py
lab/seeds_f.txt lab/finalize lab/audit.py lab/release.py lab/timeline.py lab/metrics_f.py lab/report.py lab/document.py lab/report.css lab/snowmark.svg lab/verify_delivery.py lab/delivery.py lab/preflight.py lab/check_zip.sh lab/recheck.py lab/scan_cases.py lab/seat_geometry.py lab/check_slow.py lab/validate_rgb.py lab/light.py lab/feedback.py lab/calibration.py lab/check_work.py lab/classic.py lab/prep.py lab/rest.py lab/bank.py lab/axes_view.py lab/pad_geometry.py lab/lens.py runs/lens.log lab/vis.py runs/geometry.log runs/insert_f.log lab/evidence.py lab/seats_view.py lab/check_retained.py lab/retained_view.py lab/check_edge.py lab/check_edge_yaw.py runs/edge.log runs/edge_yaw.log runs/repeat122.log runs/repeat/122/result.json runs/c/20/result.json
runs/submission.log runs/submission/submission.sha256 runs/platform.sha256 runs/classic.txt runs/profile_trial.log runs/determinism.zip runs/wide.log runs/transfer_f.log runs/clearance_d.log runs/f_validation.log
versions/e.zip evidence/e/audit.json evidence/e/results.csv'''.split()
    names+=['runs/f_'+k+'.log' for k in json.loads((OUT/'vision.json').read_text())['scenario_logs']]
    names += [p.relative_to(S).as_posix() for root in [OUT,S/'project'] for p in root.iterdir() if p.is_file()]
    for r in a['results']:
        name=Path(r['source']);names.extend([str(name),str(name.parent.parent/'summary.json'),str(name.parent.parent/'project/winter.json')])
    # Put the archive first so its fingerprint is easy to find.
    return ''.join(f'{sha((S/p).read_bytes())}  {p}\n' for p in dict.fromkeys(names))

if __name__=='__main__':
    partial='--partial' in sys.argv; a=read(partial);ds=a['results']
    assert ds
    guide=intro(a)
    if partial:
        (S/'runs/preview-readme.md').write_text('Промежуточные данные\n\n'+guide)
    else:
        assert len(ds)==5 and (S/'runs/submission.log').read_text().strip().endswith('finished 208')
        assert json.loads((OUT/'audit.json').read_text())==a
        (S/'README.md').write_text(guide)
        checksums=checksum(a);(S/'SHA256SUMS').write_text(checksums);print('files',len(checksums.splitlines()))
