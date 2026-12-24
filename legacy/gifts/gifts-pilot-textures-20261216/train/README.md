# Дообучение зрения

Состояния для продолжения лежат в отдельном архиве GiftsPilot-Training.zip, папка `fit`. У каждого этапа есть manifest.json с параметрами и перечнем входов. Состояния оптимизаторов не сохранялись. Повтор запуска из весов начинает новый цикл обучения. Для исполнения политики нужны только три ONNX из основной поставки.

| Модель | Этапы | Суммарно шагов | Начало следующего цикла |
|---|---|---:|---|
| Сегментация | seg1…seg5 | 56 600 | fit/seg5/weights.pt |
| Детекция и параметры коробки | det1…det4 | 61 200 | fit/det4/weights.pt |
| Уточнение рёбер | edge1…edge3 | 39 800 | fit/edge3/weights.pt |

Сегментатор запущен из предыдущей сети Gifts. Два остальных модуля обучены с нуля, затем продолжены на новых данных. Обучение включает прежние симуляционные примеры, 5 984 новых набора ракурсов с 34 446 экземплярами прямоугольных коробок, в том числе повторные позы. Выборка для сегментации содержит 2 904 разных текстуры [Oxford DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/) и 313 изображений граней упаковок из [Google Objectron](https://github.com/google-research-datasets/Objectron), а также процедурные материалы. Не все кадры каждого набора использовались на каждом этапе. Изменялись размеры коробок, угол, принт, отражения и свет. Для прямоугольных коробок фактический диапазон по трём осям составил 24–240, 18–176 и 10–158 мм. Это диапазон обучения зрения. Досягаемость и раскрытие пальцев проверяются отдельно.

Фото нашего стенда в обучающую выборку не входят. Основная калибровка соответствует одному стенду. Тестовые изображения DTD, пять целиком исключённых категорий DTD и материалы [ambientCG](https://huggingface.co/datasets/dream-textures/textures-color-1k) отделены до генерации. Исходные фото в архив не включены. Учитывайте условия источников, включая исследовательское использование DTD, C-UDA для Objectron и [CC0 для ambientCG](https://docs.ambientcg.com/license/).

## Новый цикл

Команды выполняются из корня Gifts. Для обучения нужен Python с PyTorch и CUDA, OpenCV, NumPy, SciPy, ONNX и пакетами среды Gifts. Для загрузки используются curl, pyarrow для коллекции ambientCG и protobuf для Objectron. Укажите Python обучающего окружения в PY. Распакуйте архив обучения в каталог, содержащий fit/. Для рендера и геометрии используется штатный run с калибровкой. Пути к подготовленным данным в исходных манифестах относятся к машине обучения.

```bash
P="$PWD/gifts-pilot-textures-20261216"
T="$P/train"
D="$PWD/new_training"
F="$PWD/GiftsPilot-Training/fit"
PY=python3
mkdir -p "$D"
"$PY" "$T/sources.py" "$D/sources" --fetch
"$PY" "$T/get_objectron.py" "$D/raw" --count 180
"$PY" "$T/objectron.py" "$D/raw" "$D/real" --take 180
./run "$T/texture_scene.py" scene "$D/winter" --fir
export SORBONNE_SCENE="$D/winter"
./run "$T/render_boxes.py" "$D/sources" "$D/data/batch1" --start 121001 --scenes 400 --poses 2 --mode varied --split train --panels 180 --backend fast --light
"$PY" "$T/fit_wrap.py" --init "$F/seg5/weights.pt" --mix "1:$D/data/batch1" --out "$D/seg" --lr .0004 --steps 4000
"$PY" "$T/map_cache.py" "$D/seg/weights.pt" "$D/maps" "$D/data/batch1"
./run "$T/make_volume.py" "$D/maps" "$D/vol"
./run "$T/make_profiles.py" "$D/maps" "$D/profiles" --data "$D/data"
"$PY" "$T/fit_detector.py" --init "$F/det4/weights.pt" --mix "1:$D/vol/batch1" --out "$D/det" --lr .0007 --steps 4000
"$PY" "$T/fit_edges.py" "$D/profiles" --init "$F/edge3/weights.pt" --out "$D/edge" --lr .0009 --steps 4000
```

Пример показывает новый цикл, без побитового повторения ранних версий генератора. Для сопоставления с базовой политикой используйте разные значения `--code` на одинаковых входах. У каждой политики своя папка с файлами seg.onnx, detector.onnx и edges.onnx.

```bash
./run "$T/render_boxes.py" "$D/sources" "$D/data/check" --start 125001 --scenes 40 --split novel --backend rtx --light
./run "$P/tests/boxes_eval.py" "$D/data/check" --still --masks --code "$P" --out "$D/results.jsonl"
./run "$P/tests/box_twin.py" "$D/sources" "$D/moves" 85300 85301 --split test --measure --code "$P"
```

В последнем тесте MuJoCo подменяет приводы. Тела и позиции создаёт диагностический генератор коробок. При запуске с `--backend fast` используется растеризация, с `--backend rtx` доступна трассировка лучей. Стандартный генератор Gifts проверяется отдельно через `gifts sim` или `tests/stand_twin.py`. Метрики записываются после остановки и успокоения сцены.
