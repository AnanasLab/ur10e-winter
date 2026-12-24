## Как повторить проверку

Нужен установленный Winter на robot-lab и свободное имя каталога. Сначала проверить SHA-256, затем запускать сам архив, без распаковки. Пример для одной сцены:

```bash
export A="$HOME/winter-agents/ornaments"
export W="$HOME/sorbonne-sim/winter-20261216"
cd "$A" && sha256sum -c ornaments.zip.sha256 || exit 1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out="$A/runs/check-760-$(date +%s)"
flock -n "$A/.isaac.lock" "$W/run" -m service.dispatch "$A/ornaments.zip" "$out" --backend isaac --limit 420 --seed 760 && cat "$out/summary.json"
```

Серия запускалась командой `./dispatch-set ornaments.zip proof 760 761 762 763 764`. Для повтора вместо `proof` взять новый префикс. Один seed фиксирует начальную расстановку, но не гарантирует идентичные задержки решений и все последующие контакты. Сборка из [code/](code/) в новый файл, если нужна:

```bash
"$W/run" -m service.projects "$A/code" "$A/rebuild-$(date +%s).zip" --team Fir --task ornaments --entry agent.py:policy --cameras wrist shoulder_down left right
```

**Данные на сервере.** [Сводка серии](logs/proof.log) и каталоги `runs/proof-760` … `runs/proof-764`: `summary.json` — результат и хеш архива, `0/manifest.json` — параметры запуска и хеши калибровок, `0/result.json` — судья, `0/decisions.jsonl` — решения, `0/steps.jsonl` и `0/contacts.json` — телеметрия. Сам диспетчер не сохранял RGB в этих запусках.

**Разбор.** [Эпизоды](report/episodes.csv) · [Шары](report/balls.csv) · [Переносы](report/carries.csv) · [Подвесы](report/holders.csv) · [Движение у чашек](report/motion.csv) · [Диагностика](report/diagnostics.csv) · [Проверки после отхода](report/checks.csv) · [Первая серия](report/base/episodes.csv) · [Вторая серия](report/second/episodes.csv). Из рабочего каталога с переменными `A` и `W`: `./dev/review_series release` пересчитывает таблицы и диаграмму из готовых журналов, не запуская симулятор. Затем `./py dev/publish.py` собирает `REPORT.md` и `REPORT.html` с открывающимися без сети иллюстрациями. Для доступа к табличным приложениям и ZIP сохраняйте относительные пути от каталога отчёта. Инструменты в `dev/`, записи, отчёт и данные не входят в ZIP.
