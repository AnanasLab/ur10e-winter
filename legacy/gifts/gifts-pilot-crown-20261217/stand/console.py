"""Operator feedback. The session journal retains the full numerical records."""

import sys
import json

JSON = False
STREAM = sys.stdout
NAMES = {"ring": "Круг", "tree": "Ёлка", None: "Цель не видна"}
FORMS = {"box": "коробка", "round": "цилиндр", "contour": "фигурный"}
CAMERAS = {"wrist": "запястье", "shoulder_down": "плечо", "left": "слева", "right": "справа"}


def mm(x):
    return str(round(1000 * x))


def dims(x):
    return " × ".join(mm(y) for y in x)


def point(x):
    return "(" + ", ".join(mm(y) for y in x) + ")"


def send(s):
    print(s, file=STREAM, flush=True)


def say(event, **d):
    if JSON:
        send(json.dumps(dict(event=event, **d), default=lambda x: x.tolist(), ensure_ascii=False))
        return
    mode = NAMES.get(d.get("mode"), "")
    if event == "driver":
        send("Драйвер    " + d["path"])
        send(f"Пальцы     {d['registers']} значений раскрытия в таблице привода")
    elif event == "calibration":
        send(
            f"Геометрия  {d['samples']} точек    расхождение TCP {d['position_mm']:.4f} мм    пальцы {d['aperture_mm']:.4f} мм"
        )
    elif event == "compiled":
        seconds = sum(b["seconds"] for b in d["blocks"])
        send(
            f"Программа  {len(d['blocks'])} блока    {seconds:.1f} с движения    {d['total_bytes']} байт"
        )
    elif event == "checked":
        send(
            f"{mode:<10} {len(d['cameras'])} камеры    {d['detected']} подарков    выбран захват {mm(d['plan']['aperture'])} мм\n"
        )
    elif event == "checked_all":
        send("Проверка пройдена. Подключения к роботу и движения не было.")
    elif event == "activate":
        send("Активирую захват. Пальцы могут двигаться.")
    elif event == "open_transit":
        send("Обхожу препятствие с раскрытыми пальцами.")
    elif event == "survey_start":
        send(f"Обзор кроны сверху. Высота камеры {mm(d['eye'][2])} мм.")
    elif event == "survey_fit":
        send(f"Центр ёлки {point(d['centre'])} мм. Контур из {d['points']} точек.")
    elif event == "survey_skip":
        send("Продолжаю с исходной оценкой кроны.")
    elif event == "combine_views":
        send("Уточняю крону по свежим кадрам.")
    elif event == "repeat_goal":
        send("Проверяю смещение ёлки на " + mm(d["shift"]) + " мм по следующему кадру.")
    elif event == "wrist_fit":
        send(f"Поправка XY   {point(d['shift'])} мм    крышка {dims(d['size'])} мм")
    elif event == "wrist_unchanged":
        send("Без поправки XY    " + d["issue"])
    elif event == "wrist_skip":
        send("Спуск отменён    " + d["issue"])
    elif event == "recording":
        send(f"Запись видео    {len(d['cameras'])} из 4 камер    {d['path']}")
    elif event == "recorded":
        for name, stats in d["streams"].items():
            if "error" in stats:
                send(f"Ошибка записи {name}    {stats['error']}")
            else:
                send(
                    f"{name}.mp4    кадров {stats['frames']}    пропусков {stats['missing']}    повторов {stats['repeated']}"
                )
    elif event == "directory":
        send("Журнал     " + str(d["path"]))
    elif event == "snapshot":
        rates = d["rates"]
        send(
            "Камеры     "
            + "    ".join(f"{CAMERAS.get(k, k)} {rates.get(k, 0):.1f} Гц" for k in d["views"])
        )
        if d["errors"]:
            send("Пропущены  " + str(d["errors"]))
        if d.get("skew_ms") is not None:
            send(f"Съёмка     разброс времени экспозиций {d['skew_ms']:.1f} мс")
        if d.get("brightness"):
            send(
                "Яркость    "
                + "    ".join(f"{CAMERAS.get(k, k)} {v}/255" for k, v in d["brightness"].items())
            )
        if d.get("telemetry") == "received":
            send(
                f"Контроллер RTDE    режим {d['mode']}    normal={d['normal']}    max |dq| {d['max_dq']:.4f} рад/с"
            )
        elif d.get("telemetry") != "not_requested":
            send("RTDE       нет измерения суставов. " + str(d["telemetry"]))
        if d.get("q") is None:
            send("Проекция  используются только неподвижные камеры с известной позой.")
    elif event == "observation":
        send("Кадры      " + d["path"])
        g = d.get("goal")
        send(
            f"Распознано {len(d['objects'])} подарков по {len(d['views'])} ракурсам за {d['seconds']:.2f} с"
        )
        if g:
            send("Цель       " + NAMES[g["mode"]] + "    центр " + point(g["xy"]) + " мм")
            if g.get("canopy"):
                send(
                    "Крона      радиус "
                    + mm(g["canopy"])
                    + " мм    просвет "
                    + mm(g["clearance"])
                    + " мм"
                )
        else:
            send("Цель       пока не видна")
        for j, o in enumerate(d["objects"], 1):
            send(
                f"  {j:>2}  {FORMS[o['form']]:<10} {point(o['xy']):<16} {dims([*o['dimensions'], o['z']])} мм    ракурсов {o['views']}"
            )
    elif event in ("plan", "preview"):
        if d.get("ready") is False:
            send("План       " + str(d.get("reason") or d.get("issues") or "нет траектории"))
            return
        if event == "preview":
            send("Расчёт без движения. Поза " + d["pose"] + ".")
            send(
                f"Стартовое раскрытие {mm(d['assumed_width'])} мм по допущению. Движение займёт около {d['programmed_seconds']:.1f} с без учёта работы пальцев."
            )
        else:
            send(f"Попытка {d['move']}    {d['seconds']:.1f} с движения")
        if d.get("method") == "slide":
            send(
                f"Подталкивание    {point(d['src'])} → {point(d['dest'])} мм    раскрытие {mm(d['aperture'])} мм"
            )
        else:
            send(
                f"Перенос    {point(d['src'])} → {point(d['dest'])} мм    опора {mm(d['z'])} мм    хват {mm(d['aperture'])} мм"
            )
        if d.get("method") == "edge":
            send("Установка у кромки для подталкивания.")
        elif d.get("staging"):
            send("Промежуточная укладка для перехвата.")
    elif event == "nudge":
        approach = "сбоку" if d.get("swivel_deg") else "прямо"
        send(f"Доталкивание коробки №{d['uid']} на {mm(d['stroke'])} мм, подход {approach}.")
    elif event == "nudge_skip":
        send("Положение коробки не подтверждено." if d["reason"] == "unconfirmed_pose"
             else "Для короткого толчка нет свободного пути.")
    elif event == "slide_result":
        if d["after"] is None:
            send("Положение после толчка пока не видно.")
        else:
            send(f"До оси ёлки по камерам    {mm(d['before'])} → {mm(d['after'])} мм")
    elif event == "cameras":
        send("Камеры     " + ", ".join(CAMERAS.get(k, k) for k in d["available"]))
        if d.get("errors"):
            send("Пропущены  " + str(d["errors"]))
    elif event == "view":
        send(
            f"{mode}    видно {d['n']}    в зоне по оценке {d['placed']}    ракурсов {len(d['cameras'])}    {d['seconds']:.2f} с"
        )
    elif event == "motion" and d["phase"] == "pregrasp":
        send(f"  Предзахват    {d['seconds']:.1f} с")
    elif event == "motion":
        title = {
            "fetch": "Подход",
            "deliver": "Перенос",
            "withdraw": "Отход",
            "recover": "Возврат",
            "slide": "Доталкивание",
        }.get(d["phase"], d["phase"])
        send(f"  {title:<10} {d['seconds']:.1f} с")
    elif event == "end":
        send(
            f"Завершено. Попыток {d['moves']}, в зоне по оценке {d['estimated']}. Скрыто в последнем кадре {len(d['hidden'])}."
        )
    elif event == "budget":
        send(f"Осталось {d['remaining']:.1f} с. Следующий перенос не укладывается в лимит.")
    elif event == "waiting_for_frames":
        send("Ожидание свежих кадров.")
    elif event == "not_ready":
        send(d["issue"])
    elif event == "viewpoint":
        send("Смена точки обзора.")
    elif event == "restored":
        send("Пальцы удерживают подарок. Продолжаю с измеренной позы.")
    elif event == "exit_gap":
        send(
            f"Хват шире ожидаемого. Для выхода пальцев оставляю {mm(d['adjusted'] - d['contact'])} мм."
        )
    elif event == "early_slip":
        send("Подарок сдвинулся в начале подъёма. Освобождаю над исходной опорой.")
    elif event == "slid":
        send("Подталкивание завершено. Обновляю сцену.")
    elif event == "released":
        send("Пальцы разжаты. Обновляю сцену.")
    elif event == "miss":
        send("Предмет не удержан. Повторное наблюдение.")
    elif event == "reobserve":
        send("Ищу другой подход. " + str(d["cause"][:2]))
    elif event == "alternative":
        send("Пробую другую траекторию. " + str(d["reason"]))
    elif event == "stop":
        send("Статус остановки  " + str(d["status"]))
