"use strict";
const $ = (s) => document.querySelector(s),
  $$ = (s) => [...document.querySelectorAll(s)],
  admin = location.pathname.startsWith("/admin/");
const tasks = { tree: "Подарки", ornaments: "Игрушки", snowmen: "Снеговики" },
  modes = { practice: "Тренировка", ranked: "Зачёт", sim: "Isaac Sim" },
  statuses = {
    queued: "В очереди",
    held: "Отложена",
    ready: "Подготовка",
    running: "Выполняется",
    review: "Судейство",
    done: "Завершена",
    cancelled: "Отменена",
    stopping: "Останавливаем",
    void: "Техсбой",
    failed: "Ошибка",
  },
  cams = {
    right: "Справа",
    left: "Слева",
    wrist: "Кисть",
    shoulder_down: "Плечо ↓",
    shoulder_up: "Плечо ↑",
  },
  nav = admin
    ? {
        desk: "Стенд и очередь",
        simulator: "Симулятор",
        history: "История",
        board: "Рейтинг",
        teams: "Команды",
        settings: "Управление",
      }
    : {
        desk: "Мои решения",
        queue: "Стенд и очередь",
        cameras: "Камеры",
        history: "История",
        board: "Рейтинг",
        docs: "Задания и SDK",
      };
const icons = {
  pause: "M8 5v14 M16 5v14",
  play: "M6 4l13 8-13 8z",
  up: "M5 15l7-7 7 7",
  down: "M5 9l7 7 7-7",
  close: "M6 6l12 12M6 18L18 6",
  next: "M4 12h16m-7-7 7 7-7 7",
  more: "M5 12h.2M12 12h.2M19 12h.2",
  group: "M4 5h16M4 10h10M4 15h16M4 20h10",
  upload: "M12 15V3m-5 5 5-5 5 5M4 14v6h16v-6",
  tree: "M3 9h18v4H3zM5 13v8h14v-8M12 9v12M12 9C-1 7 8-3 12 9c4-12 13-2 0 0",
  snowmen:
    "M16 7a4 4 0 1 1-8 0 4 4 0 1 1 8 0M18 16a6 5.5 0 1 1-12 0 6 5.5 0 1 1 12 0M12 15h.1M12 18h.1",
  ornaments: "M19.5 14a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0M9 7V4h6v3M12 4V2M5 13l4-2 6 4 4-2",
  clock: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 7v5l3 2",
  save: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  expand: "M4 10V4h6M14 4h6v6M20 14v6h-6M10 20H4v-6",
  plus: "M4 12h16M12 4v16",
  check: "M4 12l5 5L20 6",
  stop: "M5 5h14v14H5z",
  snow: "M12 1v22M2.5 6.5l19 11M2.5 17.5l19-11M9 3l3 3 3-3M9 21l3-3 3 3M3 10l4-1-1-4M18 19l-1-4 4-1M3 14l4 1-1 4M18 5l-1 4 4 1",
};
const icon = (k) => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${icons[k]}"/></svg>`;
const esc = (x) =>
  String(x ?? "").replace(
    /[&<>"']/g,
    (x) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[x],
  );
let D,
  page = nav[location.hash.slice(1)] ? location.hash.slice(1) : "desk",
  task = "ornaments",
  filter = "all",
  cam = "right",
  timer,
  busy = false,
  delta = 0,
  liveTimer,
  modalRev,
  tab = "all",
  lastRender = 0;
const dialog = $("dialog"),
  main = $("main"),
  btn = (a, t, cl = "", id = "", disabled = false, title = "") =>
    `<button type="button" class="${cl}" data-a="${a}" data-id="${id}" ${disabled ? "disabled" : ""} ${title ? 'aria-label="' + title + '" title="' + title + '"' : ""}>${t}</button>`,
  small = (a, k, title, id = "", off = false) => btn(a, icon(k), "small", id, off, title),
  run = (id) => D.runs.find((x) => x.id == id),
  project = (id) => D.projects.find((x) => x.id == id),
  pad = (n) => String(n).padStart(2, "0"),
  tm = (t) => new Date(t * 1000).toLocaleTimeString("ru", { hour: "2-digit", minute: "2-digit" }),
  duration = (t) => pad(Math.floor(t / 60)) + ":" + pad(Math.floor(t % 60)),
  taskName = (k) => `<span class="task ${k}">${icon(k)}${tasks[k]}</span>`,
  scoreLabel = (r) => (r.maximum == null ? r.score + " балл." : r.score + " из " + r.maximum),
  badge = (k) => `<span class="tag ${k}">${modes[k] || statuses[k]}</span>`,
  active = () =>
    D.runs.find(
      (r) => r.mode != "sim" && ["running", "ready", "review", "stopping"].includes(r.status),
    ),
  own = () =>
    D.runs.find(
      (r) =>
        r.team == D.actor &&
        r.mode != "sim" &&
        ["queued", "held", "ready", "running", "review", "stopping"].includes(r.status),
    ),
  sim = () => D.runs.find((r) => r.mode == "sim" && ["running", "stopping"].includes(r.status)),
  empty = (t) => `<div class="empty">${t}</div>`,
  link = (href, text) => `<a class="button" href="${href}" download>${text}</a>`;
function toast(msg) {
  const t = $(".toast");
  t.hidden = false;
  t.textContent = msg;
  clearTimeout(timer);
  timer = setTimeout(() => (t.hidden = true), 4200);
}
async function api(url, body) {
  const res = await fetch(
    url,
    body == null
      ? {}
      : {
          method: "POST",
          headers: { "X-Desk": "1" },
          body: body instanceof File ? body : JSON.stringify(body),
        },
  );
  const data = await res.json();
  if (res.status == 401) {
    D = null;
    roster = draft = null;
    login();
    throw Error("Для продолжения войдите по коду");
  }
  if (!res.ok) throw Error(data.error || "Ошибка запроса");
  return data;
}
function modal(title, body, wide = false) {
  clearInterval(liveTimer);
  dialog.className = wide ? "wide" : "";
  modalRev = D.rev;
  dialog.innerHTML = `<div class="row spread"><h2>${title}</h2>${small("close", "close", "Закрыть")}</div>${body}<div class="error"></div>`;
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
}
dialog.addEventListener("close", () => {
  if (dialog.open) return;
  dialog.innerHTML = "";
  clearInterval(liveTimer);
  modalRev = null;
});
function err(e) {
  if (dialog.open && $(".error")) $(".error").textContent = e.message;
  else toast(e.message);
}
async function refresh(force = false) {
  const x = await api("state");
  if (D && x.rev < D.rev) return;
  const changed = !D || x.rev !== D.rev;
  if (!D && admin && !location.hash && x.mode === "sim") page = "simulator";
  D = x;
  delta = x.now - Date.now() / 1000;
  document.body.classList.remove("lost");
  if (admin && page === "teams" && (!roster || roster.version !== D.rosterVersion)) await syncTeams();
  if (force || (changed && page != "settings") || !lastRender) render();
  if (D.feed) health();
}
async function act(op, fields = {}, msg = "") {
  if (busy) return;
  busy = true;
  try {
    const response = await api("action", { op, rev: modalRev ?? D.rev, ...fields });
    if (dialog.open) dialog.close();
    modalRev = null;
    await refresh(true);
    if (msg) toast(msg);
    return response;
  } catch (e) {
    err(e);
    await refresh();
  } finally {
    busy = false;
  }
}
function logo() {
  return `<a class="brand" href="#desk">${icon("snow")}Winter <span>UR10e</span></a>`;
}
function login() {
  if (dialog.open) dialog.close();
  $("header").innerHTML = logo();
  const join = !admin && /^#join=([A-Z2-9]{4}-[A-Z2-9]{4})$/.exec(location.hash);
  if (join) history.replaceState(null, "", location.pathname);
  main.innerHTML = `<form id="login" class="card pad login"><h1>${admin ? "Вход оператора" : "Вход команды"}</h1><label>${admin ? "Пароль или код оператора" : "Код команды"}<input name="code" type="password" autocomplete="current-password" required placeholder="${admin ? "" : "XXXX-XXXX"}" value="${join ? join[1] : ""}"></label>${admin ? checkbox("remember","Запомнить вход на 30 дней после настройки пароля",true) : "<small>Короткий код можно ввести без дефиса.</small>"}<button class="primary">Войти ${icon("next")}</button></form>`;
}
function render() {
  if (!D) return;
  lastRender = Date.now();
  document.title = nav[page] + " · Winter";
  $("header").innerHTML = `<div class="wrap bar">${logo()}<nav>${Object.entries(nav)
    .map(([k, v]) => `<a href="#${k}" class="${page == k ? "active" : ""}">${v}</a>`)
    .join(
      "",
    )}</nav><div class="row account">${D.mode == "demo" ? `<a class="demo" title="Открыть другую роль" href="/${admin ? "team" : "admin"}/">Демо · ${admin ? "Участник" : "Админ"} ↗</a>` : ""}<strong>${admin ? "Оператор" : esc(D.actor)}</strong>${D.mode != "demo" ? btn("logout", "Выйти", "quiet") : ""}</div></div>`;
  main.className = "wrap";
  main.innerHTML =
    (D.mode == "sim"
      ? `<div class="notice simOnly">Winter · ${esc(D.revision)} · Режим Isaac Sim · Связь с UR10e здесь не проверяется. Для вызова команды нужен режим стенда.</div>`
      : "") +
    {
      desk: admin ? desk : projects,
      queue: desk,
      cameras: camera,
      simulator,
      history: historyView,
      board,
      teams: teamsPage,
      settings,
      docs,
    }[page]();
  tick();
  health();
}
window.addEventListener("hashchange", async () => {
  if (dialog.open) dialog.close();
  page = nav[location.hash.slice(1)] ? location.hash.slice(1) : "desk";
  if (admin && D && page === "teams") { try { await syncTeams(); } catch(e) { err(e); return; } }
  render();
  scrollTo(0, 0);
});
function tick() {
  if (!D) return;
  for (const el of $$("[data-clock]")) {
    const t = Date.now() / 1000 + delta - Number(el.dataset.clock);
    el.textContent = duration(Math.max(0, +(el.dataset.limit || D.limit_s) - t));
  }
}
function health() {
  if (!admin) return updatePictures();
  const f = D.feed;
  if ($("#health") && f)
    $("#health").innerHTML =
      `<span class="tag ${f.ready ? "done" : "held"}">${f.ready ? "Данные поступают" : "Проверьте стенд"}</span><small>Камеры ${f.cameras.length}/5 · ${f.normal ? "Рука на связи" : "Нет телеметрии"} · ${f.home ? "HOME" : "Вне HOME"} · ${f.recording ? "Запись готова" : "Ошибка записи"}</small>${f.unsynced?.length ? '<small>Нет синхронизации с позой руки · ' + f.unsynced.map(k => esc(cams[k])).join(', ') + '</small>' : ''}<small>${f.q.map((a, i) => "J" + (i + 1) + " " + ((a * 180) / Math.PI).toFixed(1) + "°").join("  ·  ")}</small>`;
}
function teamPictures() {
  const full = page == "cameras";
  const pair = cam != "shoulder_up";
  const token = D.feed?.[cam];
  const base = "frame?cam=" + cam + "&pic=" + encodeURIComponent(token);
  const pane = (depth) => {
    const label = depth ? "Глубина" : "RGB";
    const source = base + (depth ? "&colors=1" : "");
    const file = base + (depth ? "&depth=1" : "&raw=1");
    return `<div class="picture">
    <div class="screen">${token ? `<img id="${depth ? "depthPreview" : "live"}" src="${source}" alt="${cams[cam]} · ${label}">` : "Ожидаем снимок"}
    <span class="osd">${label}</span>${small("full", "expand", "На весь экран")}</div>
    <div class="row spread pad">${depth ? '<small class="scale">Ближе <i></i> Дальше</small>' : '<small>' + cams[cam] + '</small>'}
    ${token ? `<a class="button" download href="${file}">${icon("save")}${depth ? "PNG 16 бит · мм" : "RGB PNG"}</a>` : ""}</div></div>`;
  };
  return `<section class="card camera snapshots ${full ? "large" : ""}">
    <div class="cap row spread"><h2>Камеры стенда</h2>${full ? '<a href="#queue">К очереди</a>' : '<a href="#cameras">Развернуть</a>'}</div>
    <div class="pad compact"><div class="switch">${Object.keys(cams).map(k => btn("cam", cams[k], k === cam ? "on" : "", k)).join("")}</div>
    <small>Снимки из буфера · ${pair ? "на карте глубины чёрный означает пропуск" : "у этой камеры только RGB"}</small></div>
    <div class="picturePair" data-pic="${token || ""}">${pane(false)}${pair ? pane(true) : ""}</div>
  </section>`;
}
function updatePictures() {
  const pair = $(".picturePair");
  const token = D.feed?.[cam];
  if (!pair || !token || pair.dataset.pic === token || document.hidden) return;
  if (!pair.dataset.pic) {
    pair.closest(".snapshots").outerHTML = teamPictures();
    return;
  }
  pair.dataset.pic = token;
  for (const el of pair.querySelectorAll("img, a")) {
    const attr = el.tagName == "IMG" ? "src" : "href";
    const url = new URL(el[attr]);
    url.searchParams.set("pic", token);
    el[attr] = url.href;
  }
}
function camera() {
  if (!admin && D.feed) return teamPictures();
  if (D.mode === "stand" && !D.feed) {
    const label = { connecting: "Подключаем камеры и телеметрию…",
      disconnecting: "Останавливаем стенд…", disconnected: "Стенд отключён" }[D.stand];
    return `<section class="card camera"><div class="cap row spread"><h2>Стенд UR10e</h2>
      <span class="tag held" role="status">${label || "Камеры недоступны"}</span></div>
      <div class="pad stack">${D.standError ? `<p class="warn">${esc(D.standError)}</p>` : ""}
      ${admin && D.stand === "disconnected"
        ? `<p>Подключение включит камеры и телеметрию. Очередь останется на паузе.</p>${btn("connect", "Подключить стенд", "primary")}`
        : "<small>Симулятор продолжает работать.</small>"}</div></section>`;
  }
  let demo = D.mode == "demo",
    keys = demo ? ["right", "left"] : Object.keys(cams);
  let pic = demo ? "static/" + cam + ".jpg" : "frame?cam=" + cam;
  return `<section class="card camera"><div class="cap row spread"><h2>Стенд UR10e</h2>${demo ? '<span class="tag">Архив</span>' : D.feed ? '<span class="tag done">Камеры</span>' : '<span class="tag held">Режим симуляции</span>'}</div>
 <div class="screen">${demo || D.feed ? `<img id="live" src="${pic}" alt="Камера · ${cams[cam]}"><span class="osd">CAM ${pad(Object.keys(cams).indexOf(cam) + 1)} &nbsp; ${cams[cam]}</span>${small("full", "expand", "На весь экран")}` : "Камеры доступны в режиме стенда"}</div>
 <div class="pad compact">${demo || D.feed ? `<div class="switch">${keys.map((k) => btn("cam", cams[k], k == cam ? "on" : "", k)).join("")}</div>` : ""}
 <div id="health">${demo ? "<small>Кадры со стенда · 19 декабря. В демо рука не движется, код не исполняется.</small>" : ""}</div>
 ${D.feed ? `<div class="row">${link("frame?cam=" + cam + "&raw=1", "Кадр PNG")}${link("telemetry", "Телеметрия")}</div>` : ""}
 ${admin && D.stand === "connected" ? `<div class="disk row">${btn("disconnect", icon("stop") + "Остановить стенд", "danger")}</div>` : ""}
 ${admin ? `<div class="disk row spread"><span>Свободно на диске</span><strong>${D.free} ГиБ</strong></div>` : ""}</div></section>`;
}
function current() {
  const r = active(),
    first = run(D.queue[0]),
    p = r && project(r.pid);
  if (!r)
    return `<section class="card now row spread"><div><div class="eyebrow">${D.paused ? "Выдача приостановлена" : "Следующая заявка"}</div>
 <h2>${first ? esc(first.team) + ' <span class="dot">·</span> ' + tasks[first.task] : D.mode === "sim" ? "Режим симуляции" : "Стенд свободен"}</h2>
 ${first ? `<small>№ ${pad(first.id)} &nbsp; / &nbsp; ${modes[first.mode]} ${first.v ? " · v" + first.v : ""}</small>` : "<small>Нет ожидающих команд</small>"}</div>
 ${first && admin ? btn("pick", "Вызвать " + icon("next"), "primary", first.id, D.paused || D.mode === "sim") : ""}</section>`;
  return `<section class="card now"><div class="row spread"><div><div class="eyebrow">${statuses[r.status]} · № ${pad(r.id)}</div><h2>${esc(r.team)} <span class="dot">·</span> ${tasks[r.task]}</h2><small>${modes[r.mode]} ${p ? " · v" + p.v + " · " + esc(p.entry) : ""}</small></div>
 <div class="row">${r.status == "running" ? (r.start ? `<b class="timer" data-clock="${r.start}" data-limit="${D.mode == "demo" ? 12 : D.limit_s}"></b>` : "<small>Подготовка HOME и захвата</small>") : ""}
 ${!admin ? "" : r.status == "ready" ? small("release", "up", "Вернуть в начало очереди", r.id) + btn("authorize", "Допуск и старт", "primary", r.id, D.paused || D.mode == "sim") : r.status == "running" ? btn("stop", icon("stop") + "Завершить", "red", r.id) : r.status == "review" ? btn("judge", "Оценить", "primary", r.id) : ""}</div></div>
 ${admin && r.status == "review" ? `<div class="row foot">${btn("detail", "Запись", "", r.id)}${btn("fault", "Технический сбой", "", r.id)}</div>` : ""}
 ${r.error ? `<p class="warn">${esc(r.error)}</p>` : ""}</section>`;
}
function queueRow(r, held = false) {
  const i = D.queue.indexOf(r.id),
    mine = r.team === D.actor;
  return `<div class="qrow ${mine ? "mine" : ""}"><span class="num">${held ? "–" : pad(i + 1)}</span><div class="name"><b>${esc(r.team)}</b><small>${mine ? "Ваша команда · " : ""}${r.v ? "v" + r.v + " · " : ""}${tm(r.created)}${r.sourceSim ? " · Sim № " + r.sourceSim : ""}</small></div>${taskName(r.task)}${badge(r.mode)}
 <div class="row controls">${admin ? (held ? btn("restore", "Вернуть", "", r.id) + small("cancel", "close", "Снять заявку", r.id) : small("up", "up", "Выше", r.id, i === 0) + small("down", "down", "Ниже", r.id, i === D.queue.length - 1) + btn("pick", "Вызвать", "pick", r.id, !!active() || D.paused || D.mode === "sim") + small("more", "more", "Действия с заявкой", r.id)) : mine ? btn("cancel", "Снять", "", r.id) : ""}</div></div>`;
}
function waitEstimate(position) {
  if (!position || D.paused) return "";
  const a = active(),
    sec =
      (position - 1) * D.limit_s +
      (a && a.status != "review"
        ? a.start
          ? Math.max(0, D.limit_s - D.now + a.start)
          : D.limit_s
        : 0);
  return sec > 0
    ? " · до " + Math.ceil(sec / 60) + " мин работы руки перед вами, без подготовки и судейства"
    : " · следующая на вызов";
}
function simulator() {
  const activeRun = sim();
  const status = D.simBusy ? "Симулятор занят" : "Симулятор свободен";
  const recent = D.runs
    .filter((r) => r.mode === "sim")
    .reverse()
    .slice(0, 12);
  return `<div class="heading row spread"><h1>Симулятор</h1><a class="button primary" href="${admin ? "#teams" : "#desk"}">${admin ? "Управление командами" : "Мои решения"} ${icon("next")}</a></div>
  <div class="stack">
  <section class="card pad row spread"><div><div class="eyebrow">${status}</div><h2>${activeRun ? esc(activeRun.team) + " · " + tasks[activeRun.task] + " · v" + activeRun.v : "Isaac Sim"}</h2></div>
  ${activeRun ? btn("follow", "Наблюдать", "primary", activeRun.id) : admin ? `<span>Команд · ${D.teams.length}</span>` : ""}</section>
  <div class="row spread"><h2>Последние попытки</h2><a href="#history">Вся история →</a></div>
  ${runs(recent)}
  <h2>Загруженные решения</h2><section class="card">${
    [...D.projects]
      .reverse()
      .map(
        (p) =>
          `<div class="version pad row spread"><div><h3>${esc(p.team)} · ${tasks[p.task]} · v${p.v}</h3><small>${esc(p.entry)} · ${p.digest.slice(0, 12)}</small></div><div class="row">${sendButton(lastSim(p))}${link("project?id=" + p.id, "Скачать ZIP")}</div></div>`,
      )
      .join("") || empty("Решений пока нет")
  }</section></div>`;
}
function desk() {
  const held = D.runs.filter((r) => r.status == "held"),
    rows = D.queue.map(run).filter((r) => filter == "all" || r.task == filter);
  const mine = own(),
    position = mine ? D.queue.indexOf(mine.id) + 1 : 0;
  return `<div class="heading row spread"><h1>Стенд и очередь</h1><div class="row">${admin ? btn("sort", icon("group") + "По заданиям", "", "", D.queue.length < 2, "Сгруппировать по заданиям") + btn("pause", icon(D.paused ? "play" : "pause") + (D.paused ? "Продолжить выдачу" : "Пауза очереди"), D.paused ? "primary" : "", "", D.mode === "stand" && !D.feed) : `<a class="button primary" href="#desk">Мои решения ${icon("next")}</a>`}</div></div>
 ${D.paused ? '<div class="notice">Выдача приостановлена. Новые заявки принимаются по правилам этапа.</div>' : ""}
 ${mine ? `<div class="notice">Ваша заявка № ${mine.id} · ${statuses[mine.status]} ${position ? " · место " + position + " из " + D.queue.length + waitEstimate(position) : ""}</div>` : ""}
 <div class="columns"><div class="stack">${current()}<section class="card"><div class="cap row spread"><h2>Очередь <span class="count">${D.queue.length}</span></h2>
 <select aria-label="Фильтр заданий" id="filter">${Object.entries({ all: "Все задания", ...tasks })
   .map(([k, t]) => `<option value="${k}" ${filter == k ? "selected" : ""}>${t}</option>`)
   .join("")}</select></div>
 <div class="qrow labels"><span>№</span><span>Команда</span><span>Задание</span><span>Тип</span><span></span></div>
 ${rows.map((r) => queueRow(r)).join("") || empty("Нет заявок")}</section>${held.length ? `<section class="card"><div class="cap"><h2>Отложены · ${held.length}</h2></div>${held.map((r) => queueRow(r, true)).join("")}</section>` : ""}</div>
 <aside class="stack">${camera()}${admin ? `<div class="card pad"><div class="row spread"><h3>Этап</h3><a href="#settings">Настроить</a></div><p>${phase(D.settings.phase)}</p><small>Квоты на задание · ${D.settings.practice} трен. / ${D.settings.ranked} зач.</small></div>` : ""}</aside></div>`;
}
function phase(k) {
  return {
    both: "Тренировки и зачёт",
    practice: "Тренировки",
    ranked: "Зачёт",
    closed: "Приём закрыт",
  }[k];
}
function taskSwitch() {
  return `<div class="switch tasks">${Object.keys(tasks)
    .map((k) => btn("task", taskName(k), k == task ? "on" : "", k))
    .join("")}</div>`;
}
function projects() {
  const list = D.projects.filter((p) => p.task == task).reverse(),
    r = own(),
    s = sim();
  return `<div class="heading row spread"><h1>Мои решения</h1>${btn("upload", icon("upload") + "Загрузить ZIP", "primary")}</div>
 ${taskSwitch()}<div class="columns"><div class="stack">
 ${r ? `<a href="#queue" class="card now row spread"><div><div class="eyebrow">${statuses[r.status]} · ${modes[r.mode]}</div><h2>${tasks[r.task]} · v${r.v}</h2></div>${r.status == "queued" ? "Место " + (D.queue.indexOf(r.id) + 1) : "Стенд"} ${icon("next")}</a>` : ""}
 ${s ? `<div class="card now row spread"><h2>Isaac Sim · ${tasks[s.task]}</h2>${btn("follow", "Наблюдать", "primary", s.id)}</div>` : ""}
 <section class="card"><div class="cap row spread"><h2>Версии <span class="count">${list.length}</span></h2>${link("sample?task=" + task, "Пример ZIP " + icon("save"))}</div>
 ${
   list
     .map(
       (
         p,
       ) => `<div class="version pad"><div class="row spread"><h3>${tasks[p.task]} · v${p.v}</h3><a href="project?id=${p.id}" download>${p.digest.slice(0, 12)} ↓</a></div>
 <p>${esc(p.entry)} · ${p.api} · ${p.cameras.length} кам. · ${tm(p.created)}</p>
 <div class="row">${btn("simulate", icon("play") + "Isaac Sim", "", p.id, D.simBusy, D.simBusy ? "Симулятор занят" : "")}${lastSim(p) ? sendButton(lastSim(p)) : D.mode === "sim" ? "" : STAGES.map((k) => btn("join-" + k, modes[k], k == "practice" ? "primary" : "", p.id, D.mode == "sim" || !!r || !D.left[task][k] || !["both", k].includes(D.settings.phase) || !D.settings.tasks.includes(task))).join("")}</div></div>`,
     )
     .join("") || empty("Скачайте пример или загрузите свой проект.")
 }</section>
 <div class="row spread"><h2>Последние попытки</h2><a href="#history">Вся история →</a></div>${runs(
   D.runs
     .filter((r) => r.team === D.actor && r.task == task)
     .reverse()
     .slice(0, 4),
 )}</div>
 <aside class="stack">
 ${D.mode === "sim" ? `<div class="card pad"><h3>${D.simBusy ? "Симулятор занят" : "Симулятор свободен"}</h3></div>` : ""}
 <a href="#queue" class="card pad stack"><div class="row spread"><h3>Очередь на стенд · ${D.queue.length}</h3>${icon("next")}</div><small>${phase(D.settings.phase)} · ${tasks[task]}</small>${STAGES.map((k) => `<div class="disk row spread">${modes[k]}<b>${D.left[task][k]} из ${D.settings[k]}</b></div>`).join("")}</a>
 <a class="card" href="#docs"><img class="scene" src="static/${task == "tree" ? "gifts" : task}_left.jpg"><div class="pad row spread"><b>Задание и SDK</b>${icon("next")}</div></a></aside></div>`;
}
const STAGES = ["practice", "ranked"];
function lastSim(p) {
  return D.runs.findLast((r) => r.pid === p.id && r.mode === "sim" && r.status === "done");
}
function sendButton(r) {
  if (!r || r.mode !== "sim" || r.status !== "done" || !project(r.pid)) return "";
  return btn(
    "send-stand",
    "На стенд",
    "primary",
    r.id,
    false,
    "В очередь на UR10e из попытки № " + r.id,
  );
}
function sendDialog(r) {
  const p = project(r.pid);
  const c = D.settings;
  const attempts = D.runs.filter(
    (x) => x.team === p.team && x.mode !== "sim" && !["cancelled", "void"].includes(x.status),
  );
  const activeRun = attempts.find((x) => x.status !== "done");
  const remaining = (k) =>
    Math.max(0, c[k] - attempts.filter((x) => x.task === p.task && x.mode === k).length);
  const stages = STAGES.filter((k) => [k, "both"].includes(c.phase) && remaining(k) > 0);
  const reason = activeRun
    ? "У команды уже есть заявка № " + activeRun.id + "."
    : !c.tasks.includes(p.task)
      ? "Задание отключено."
      : c.phase === "closed"
        ? "Приём заявок на стенд закрыт."
        : !stages.length
          ? "У команды нет доступных попыток на открытом этапе."
          : "";
  modal(
    "В очередь на UR10e",
    `<div class="stack"><h3>${esc(p.team)} · ${tasks[p.task]} · v${p.v}</h3>
    <div>Isaac Sim № ${r.id} · seed ${r.seed} · ${scoreLabel(r)}<br><small>${esc(p.entry)} · SHA-256 ${p.digest.slice(0, 12)}</small></div>
    ${r.revision !== D.revision ? `<small>Симуляция выполнена на версии Winter ${esc(r.revision)}. Сейчас установлена ${esc(D.revision)}.</small>` : ""}
    ${
      reason
        ? `<p class="notice">${reason}</p>${admin && !activeRun ? '<a href="#settings">Настроить этап и квоты</a>' : `<a href="#${admin ? "desk" : "queue"}">Открыть очередь</a>`}`
        : `<p>Выберите тип попытки. Заявка резервирует одну попытку команды. Движение разрешает оператор у стенда отдельно.</p>
    ${stages.map((k) => btn("enqueue-" + k, modes[k] + " · осталось " + remaining(k), k === "practice" ? "primary" : "", r.id)).join("")}`
    }</div>`,
  );
}
function runs(lst) {
  return `<section class="card">${lst.map((r) => `<div class="hist"><div><b>${esc(r.team)} · № ${r.id}</b><small>${tm(r.created)} ${r.v ? "· v" + r.v : ""}</small></div>${taskName(r.task)}${badge(r.mode)}<span>${r.score == null ? statuses[r.status] : scoreLabel(r)}</span>${btn(r.status == "running" && r.mode == "sim" ? "follow" : "detail", "Открыть", "", r.id)}</div>`).join("") || empty("Попыток пока нет")}</section>`;
}
function historyView() {
  let items = D.runs.filter(
    (r) =>
      (admin || r.team == D.actor) &&
      !["queued", "held", "ready"].includes(r.status) &&
      (tab == "all" || r.mode == tab),
  );
  return `<div class="heading row spread"><h1>История</h1><div class="switch">${Object.entries({
    all: "Все",
    ...modes,
  })
    .map(([k, v]) => btn("tab", v, tab == k ? "on" : "", k))
    .join("")}</div></div>${runs(items.reverse())}
 <div class="card pad row spread demoPanel"><div><h3>Пример разбора · Isaac Sim</h3><small>Подарки, seed 5 · четыре камеры и телеметрия</small></div>${btn("example", "Открыть запись")}</div>`;
}
function board() {
  return `<div class="heading"><h1>Рейтинг</h1><p>${D.mode == "demo" ? "Демонстрационные баллы. " : ""}Только зачёт на стенде · ${D.settings.formula == "best" ? "лучшая попытка по каждому заданию" : "сумма всех зачётных попыток"}</p></div>
 ${
   !admin && !D.settings.publish
     ? empty("Результаты ещё не опубликованы")
     : `<div class="card scroll"><table><thead><tr><th>Место</th><th>Команда</th>${Object.values(tasks)
         .map((v) => "<th>" + v + "</th>")
         .join("")}<th>Итого</th></tr></thead><tbody>${D.board
         .map(
           (b, i) =>
             `<tr><td>${D.board.findIndex((x) => x.total == b.total) + 1}</td><td><b>${esc(b.team)}</b></td>${Object.keys(
               tasks,
             )
               .map((k) => "<td>" + (b.cells[k] ?? "—") + "</td>")
               .join("")}<td><b>${b.total}</b></td></tr>`,
         )
         .join(
           "",
         )}</tbody></table></div><h2 class="heading">Зачётные попытки</h2>${runs(D.runs.filter((r) => r.mode == "ranked" && r.status == "done").reverse())}`
 }`;
}
function settings() {
  const c = D.settings,
    actions = {
      pick: "Вызов",
      up: "Выше",
      down: "Ниже",
      first: "В начало",
      last: "В конец",
      sort: "Группировка",
      hold: "Отложена",
      restore: "Возвращена",
      release: "В очередь",
      start: "Допуск",
      clock: "Старт",
      stop: "Остановка",
      score: "Баллы",
      void: "Техсбой",
      retry: "Повтор",
      cancel: "Снята",
      pause: "Пауза",
      disconnect: "Остановка стенда", disconnected: "Стенд отключён",
      connect: "Подключение стенда", connected: "Стенд подключён", standError: "Ошибка стенда",
      add: "Загрузка",
      join: "Заявка",
      settings: "Настройки",
      team: "Команда", register: "Состав команды", rotate: "Смена кода",
      removeMember: "Удаление участника", distribute: "Распределение", importCSV: "Импорт CSV",
      create: "Создание",
      restart: "Перезапуск",
      finish: "Завершение",
    };
  return `<div class="heading"><h1>Управление</h1></div><div class="columns"><form class="card pad stack" id="settings" data-rev="${D.rev}"><h2>Регламент</h2><label>Открытый этап<select name="phase">${["closed", "practice", "ranked", "both"].map((k) => `<option value="${k}" ${c.phase == k ? "selected" : ""}>${phase(k)}</option>`).join("")}</select></label>
 <div class="row">${STAGES.map((k) => `<label class="flex">${modes[k]} · на задание<input type="number" min="0" max="999" name="${k}" required value="${c[k]}"></label>`).join("")}</div>
 <div class="row">${Object.keys(tasks)
   .map((k) => checkbox(k, tasks[k], c.tasks.includes(k)))
   .join("")}</div>
 <label>Подсчёт рейтинга<select name="formula"><option value="best">Лучший результат по каждому заданию</option><option value="sum" ${c.formula == "sum" ? "selected" : ""}>Сумма всех попыток</option></select></label>
 ${checkbox("publish", "Опубликовать рейтинг и видео зачётных попыток", c.publish)}
 <small>Этап регулирует приём новых заявок. Смена этапа сохраняет текущую очередь.</small><button class="primary">Сохранить</button></form>
 <div class="stack"><div class="card pad stack"><h2>Команды · ${D.teams.length}</h2><a href="#teams" class="button">Составы и приглашения</a></div>
 ${D.mode !== "demo" ? `<div class="card pad stack"><h2>Вход оператора</h2><p>${D.passwordSet ? "Пароль сохранён и действует после перезапуска." : "Задайте постоянный пароль, чтобы не вводить новый код после перезапуска."}</p>${teamAction("password",D.passwordSet ? "Сменить пароль" : "Задать пароль")}</div>` : ""}</div></div>
 <h2 class="heading">Журнал действий</h2><div class="card pad">${[...D.audit]
   .reverse()
   .map(
     (e) =>
       `<div class="line">${tm(e.at)} · ${esc(e.actor)} · ${actions[e.action] || esc(e.action)} ${e.id ? "№ " + e.id : ""} <small>${e.details != null ? esc(JSON.stringify(e.details)) : ""}</small></div>`,
   )
   .join("")}</div>`;
}
function docs() {
  const shellTeam = esc("'" + D.actor.replaceAll("'", "'\\''") + "'");
  const title = {
      tree: "Подарки под ёлку",
      ornaments: "Игрушки на ёлку",
      snowmen: "Сборка снеговиков",
    }[task],
    rule = {
      tree: `По 1 баллу за устойчивый подарок. Центр в пределах ${D.rules.gift_radius_m * 1000} мм от оси ствола и на высоте ${D.rules.gift_height_m.map((v) => v * 1000).join("–")} мм. При падении ёлки результат обнуляется.`,
      ornaments: `Шар на магнитной чашке даёт ${D.rules.ball_points} балл. Звезда на верхней ветке с наклоном до ${D.rules.star_tilt_deg}° даёт ${D.rules.star_points} балла. Время проверки после остановки — ${D.rules.final_observation_s.ornaments} с.`,
      snowmen:
        "1 балл за собранную фигуру. Основание стоит на столе, шипы входят в отверстия, детали касаются. Подходит любая из трёх голов. Фигура должна простоять две секунды.",
    }[task];
  return `<div class="heading"><h1>Задания и SDK</h1></div>${taskSwitch()}<div class="columns"><div class="stack"><div class="card pad stack"><h2>${title}</h2><p>${rule}</p><small>До ${D.limit_s} секунд на попытку. Симуляция служит для отладки. Зачёт ставит судья после запуска на UR10e.</small></div>
 <section class="card pad stack"><h2>Как отправить решение</h2><p>Скачайте комплект и распакуйте его. Замените код в examples/gym/agent.py. На вход run(env) поступает среда с методами reset() и step().</p><pre>python3 -m service.projects examples/gym solution.zip --team ${shellTeam} --task ${task}</pre>
 <p>В «Моих решениях» выберите задание и загрузите solution.zip до 128 МиБ. Один и тот же архив подходит для симулятора и стенда.</p><div class="row">${link("static/kit.zip", "Сборщик, CAD и пример")}${link("static/PLATFORM.md", "Справочник SDK")}${link("static/spec.json", "Параметры")}</div></section></div>
 <aside class="card"><img class="scene" src="static/${task == "tree" ? "gifts" : task}_left.jpg"><div class="pad"><h3>Пример раскладки · Isaac Sim</h3><p>На стенде предметы расставляются случайно.</p><a href="#queue">${D.mode === "sim" ? "Симулятор" : "Камеры стенда"} →</a></div></aside></div>`;
}
function checkbox(k, label, checked = false, req = false) {
  return `<label class="check"><input type="checkbox" name="${k}" ${checked ? "checked" : ""} ${req ? "required" : ""}>${label}</label>`;
}
function form(op, content, label, cl = "primary") {
  return `<form id="${op}" class="stack">${content}<button class="${cl}">${label}</button></form>`;
}
function describe(r) {
  return `<p>№ ${r.id} · ${esc(r.team)} · ${tasks[r.task]} · ${modes[r.mode]} ${r.v ? "· v" + r.v : ""}${r.sourceSim ? " · из Isaac Sim № " + r.sourceSim : ""}</p>`;
}
function judge(r) {
  let text = {
    tree: "Засчитано подарков",
    snowmen: "Собрано снеговиков",
    ornaments: "Шаров на креплениях",
  }[r.task];
  modal(
    r.status == "done" ? "Исправить оценку" : "Судейство",
    form(
      "score",
      describe(r) +
        `<label>${text}<input type="number" name="count" min="0" max="${D.counts[r.task]}" value="${r.count ?? ""}" required></label>` +
        (r.task == "snowmen"
          ? '<label>Из них выровнено по лицу и пуговицам<input type="number" min="0" max="' +
            D.counts.snowmen +
            '" name="aligned" value="' +
            (r.aligned ?? 0) +
            '"></label>'
          : checkbox(
              "extra",
              r.task == "tree" ? "Ёлка упала · 0 баллов" : "Звезда засчитана · +" + D.rules.star_points,
              r.extra,
            )) +
        `<label>${r.status == "done" ? "Причина изменения" : "Комментарий"}<input name="note" maxlength="400" ${r.status == "done" ? "required" : ""}></label><h3 id="total"></h3>`,
      "Сохранить результат",
    ),
  );
  $("#score").oninput = () => {
    let f = new FormData($("#score"));
    $("#total").textContent =
      "Итого · " +
      (r.task == "tree" && f.has("extra") ? 0 : +f.get("count") + (f.has("extra") ? 3 : 0));
  };
  $("#score").oninput();
}
let focusID;
document.addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-a]");
  if (!b || busy) return;
  const a = b.dataset.a,
    id = +b.dataset.id,
    r = run(id),
    p = project(id),
    key = b.dataset.id;
  if (id) focusID = id;
  try {
    if (a.startsWith("teams-")) { await teamsClick(a.slice(6), key); return; }
    if (a === "disconnect") {
      const current = active();
      const effect = current?.status === "ready" ? `Заявка № ${current.id} вернётся в начало очереди. `
        : ["running", "stopping"].includes(current?.status) ? `Попытка № ${current.id} завершится и перейдёт на судейство. ` : "";
      modal("Остановить стенд?", `<p>${effect}Очередь встанет на паузу. После остановки отключатся камеры и телеметрия. Симулятор продолжит работать.</p>
        <p class="notice">Программная остановка не заменяет аварийный останов.</p>
        <div class="row">${btn("close", "Отмена")}${btn("confirmDisconnect", "Остановить стенд", "red")}</div>`);
      return;
    }
    if (a === "confirmDisconnect") return await act("disconnect");
    if (a == "close") {
      dialog.close();
      return;
    }
    if (a == "logout") {
      await api("logout", {});
      location.reload();
      return;
    }
    if (a == "task") {
      task = key;
      render();
      return;
    }
    if (a == "tab") {
      tab = key;
      render();
      return;
    }
    if (a == "cam") {
      cam = key;
      render();
      return;
    }
    if (a == "full") {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await b.closest(".screen").requestFullscreen();
      return;
    }
    if (a === "send-stand") {
      sendDialog(r);
      return;
    }
    if (a.startsWith("enqueue-")) {
      const match = project(r.pid);
      const response = await act(
        "join",
        { pid: r.pid, mode: a.slice(8), sourceSim: r.id, digest: match.digest },
        "Заявка добавлена в очередь",
      );
      if (response) location.hash = admin ? "desk" : "queue";
      return;
    }
    if (a == "more")
      modal(
        "Заявка № " + id,
        describe(r) +
          `<div class="stack">${btn("first", "Сделать следующей", "", id)}${btn("last", "Переместить в конец", "", id)}${btn("hold", "Отложить до вызова", "", id)}${btn("detail", "Карточка решения", "", id)}${btn("cancel", "Снять заявку", "danger", id)}</div>`,
      );
    else if (a == "cancel")
      modal("Снять заявку?", describe(r) + btn("remove", "Снять и вернуть квоту", "red", id));
    else if (a == "remove") await act("cancel", { id });
    else if (a == "authorize") {
      const x = project(r.pid),
        real = D.mode == "stand";
      modal(
        real ? "Физическое движение UR10e" : "Демонстрационная попытка",
        form(
          "start",
          describe(r) +
            `<p>${esc(x.entry)} · ${x.api} · ${esc(x.cameras.join(", "))}<br>${r.sourceSim ? "Isaac Sim № " + r.sourceSim + " · " : ""}SHA-256 · ${x.digest.slice(0, 12)} · ${D.limit_s} с</p>
 ${real ? `<p>Winter · ${esc(D.revision)} · TCP до ${D.feed.tcp_speed} м/с · ${D.feed.joint_speed} рад/с · ${D.feed.joint_accel} рад/с²</p><div class="notice">После возврата в HOME рука подождёт 2,5 с. После проверки покоя захват полностью раскроется. Если рука уже в HOME, пауза пройдёт после раскрытия. Оператор должен находиться у стенда. Программное завершение не заменяет аварийный останов.</div>` : "<p>Тест интерфейса длится 12 секунд. Код и оборудование не запускаются.</p>"}` +
            checkbox("scene", "Сцена подготовлена, в зоне движения нет людей", false, true) +
            checkbox("clear", "Захват пуст, путь в HOME и место для полного раскрытия свободны", false, true) +
            (real && D.feed.home
              ? checkbox("resumeIdle", "После прерывания захвата · проверил, что пальцы неподвижны и свободны. Разрешаю раскрыть их из текущего положения", false, false) +
                "<small>Только для остановки до цели в HOME. Проверим захват трижды. Старая команда не повторится.</small>"
              : "") +
            (real
              ? `<label>Подтвердите вводом UR10e ${x.digest.slice(0, 12)}<input name="confirm" required autocomplete="off"></label>`
              : ""),
          real ? "Разрешить движение и запустить" : "Запустить демо",
          real ? "red" : "primary",
        ),
      );
    } else if (a == "judge") judge(r);
    else if (a == "fault")
      modal(
        "Технический сбой",
        form(
          "fault",
          describe(r) +
            checkbox("retry", "Поставить эту версию первой на повтор", true),
          "Аннулировать попытку",
        ),
      );
    else if (a == "upload")
      modal(
        "Загрузить решение",
        form(
          "upload",
          `<p>${tasks[task]} · ${esc(D.actor)} · формат winter-project-v2</p><input type="file" name="zip" accept=".zip" required><small>До 128 МиБ. Сервер проверит архив и сохранит версию без выполнения кода.</small>`,
          "Проверить и загрузить",
        ),
      );
    else if (a == "simulate")
      modal(
        "Запуск в Isaac Sim",
        form(
          "simulate",
          `<p>${tasks[p.task]} · v${p.v} · ${D.mode == "demo" ? "Демо без исполнения кода" : "1×"}</p><label>Seed раскладки<input name="seed" type="number" min="0" max="2147483647" value="${b.dataset.seed || 5}" required></label>`,
          "Запустить",
        ),
      );
    else if (a.startsWith("join-")) {
      let m = a.slice(5);
      modal(
        modes[m] + " на UR10e",
        `<p>${tasks[p.task]} · v${p.v} · ${p.digest.slice(0, 12)}</p><p>Заявка займёт одну попытку из ${D.left[p.task][m]}. Старт подтверждает оператор.</p>${btn("submit-" + m, "Встать в очередь", "primary", id)}`,
      );
    } else if (a.startsWith("submit-")) {
      const res = await act("join", { pid: id, mode: a.slice(7) });
      if (res) location.hash = "queue";
    } else if (a == "detail") await detail(r);
    else if (a == "example") await detail(null);
    else if (a == "follow") follow(r);
    else if (a == "replay") {
      focusID = r.pid;
      modal(
        "Повтор в Isaac Sim",
        form(
          "simulate",
          `<label>Seed<input name="seed" type="number" value="${r.seed}" required></label>`,
          "Запустить",
        ),
      );
    } else if (a == "reload") location.reload();
    else await act(a, id ? { id } : {});
  } catch (e) {
    err(e);
  }
});
document.addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target,
    x = new FormData(f),
    fields = Object.fromEntries(x),
    id = focusID;
  try {
    if (f.id.startsWith("teams-")) { await teamsSubmit(f.id.slice(6),x,fields); return; }
    switch (f.id) {
      case "login":
        await api("login", {...fields,remember:x.has("remember")});
        await refresh(true);
        break;
      case "settings":
        await act(
          "settings",
          {
            ...fields,
            practice: +fields.practice,
            ranked: +fields.ranked,
            publish: x.has("publish"),
            tasks: Object.keys(tasks).filter((k) => x.has(k)),
            rev: +f.dataset.rev,
          },
          "Настройки сохранены",
        );
        break;
      case "start":
        await act("start", {
          id,
          digest: project(run(id).pid).digest,
          confirm: fields.confirm,
          clear: x.has("clear"),
          resumeIdle: x.has("resumeIdle"),
          scene: x.has("scene"),
        });
        break;
      case "fault":
        await act(x.has("retry") ? "retry" : "void", { id });
        break;
      case "score":
        await act(
          "score",
          {
            id,
            count: +fields.count,
            aligned: +(fields.aligned || 0),
            extra: x.has("extra"),
            note: fields.note,
          },
          "Оценка сохранена",
        );
        break;
      case "simulate": {
        let ret = await act("join", { mode: "sim", pid: id, seed: +fields.seed });
        if (ret) follow(run(ret.id));
        break;
      }
      case "upload": {
        const b = f.querySelector("button");
        b.disabled = true;
        try {
          const res = await api("upload?task=" + task, fields.zip);
          dialog.close();
          await refresh(true);
          toast("Проверено · v" + project(res.project).v);
        } finally {
          b.disabled = false;
        }
        break;
      }
    }
  } catch (e) {
    err(e);
  }
});
document.addEventListener("change", (e) => {
  if (e.target.id == "filter") {
    filter = e.target.value;
    render();
  }
});

function follow(r) {
  const p = project(r.pid),
    camera = p?.cameras[0];
  modal(
    "Isaac Sim · " + tasks[r.task],
    `<div class="row spread"><p>Seed ${r.seed} · v${r.v}</p>${btn("stop", "Остановить", "red", r.id)}</div><p id="stat">${D.mode == "demo" ? "Демо без исполнения кода" : "Инициализация среды…"}</p>
 ${D.mode != "demo" && camera ? `<div class="switch">${p.cameras.map((k) => `<button data-simcam="${k}">${cams[k]}</button>`).join("")}</div><img class="scene" id="simframe" alt="Ожидание первого кадра">` : ""}<pre id="log"></pre>`,
  );
  const panel = $("#stat");
  let k = camera;
  $$("[data-simcam]").forEach((b) => (b.onclick = () => (k = b.dataset.simcam)));
  liveTimer = setInterval(async () => {
    if (!panel.isConnected || !dialog.open) return;
    const x = run(r.id);
    if (!x) return;
    if (!["running", "stopping"].includes(x.status)) {
      clearInterval(liveTimer);
      await detail(x, 60, dialog.firstElementChild);
      return;
    }
    if (D.mode == "demo") return;
    const m = await api("recent?id=" + r.id);
    if (!panel.isConnected || !dialog.open) return;
    if (m.state) {
      $("#stat").textContent =
        m.t.toFixed(2) +
        " с · " +
        m.state.q.map((a) => ((a * 180) / Math.PI).toFixed(1) + "°").join(" · ");
      if (k && $("#simframe") && $("#simframe").complete)
        $("#simframe").src = "simframe?id=" + r.id + "&cam=" + k + "&t=" + Date.now();
    }
    $("#log").textContent = m.log || "";
  }, 700);
}
// Read small logs in the signed-in page. A separate browser download can
// fail on the LAN's self-signed HTTPS listener. Keep videos and SQLite streamed.
async function saveLog(e) {
  const a = e.target.closest("a[download]");
  if (!a) return;
  const name = new URL(a.href).searchParams.get("name");
  if (!name || !/\.(jsonl?|txt)$/.test(name)) return;
  e.preventDefault();
  if (a.hasAttribute("aria-busy")) return;
  a.setAttribute("aria-busy", "true");
  const error = dialog.querySelector(".error");
  error.textContent = "";
  try {
    for (let attempt = 0; attempt < 3; attempt++) {
      a.textContent = attempt ? "Повторяем загрузку…" : "Загружаем…";
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 30000);
      let blob;
      try {
        const res = await fetch(a.href, { signal: controller.signal });
        if (res.status === 401) {
          error.textContent = "Сессия истекла. Войдите по коду и скачайте файл снова.";
          return;
        }
        if (res.status >= 400 && res.status < 500) {
          error.textContent = "Файл недоступен. Откройте попытку заново.";
          return;
        }
        if (res.status !== 200) throw Error();
        blob = await res.blob();
        if (res.headers.get("Content-Length") !== String(blob.size)) throw Error();
      } catch {
        if (attempt === 2) throw Error();
        await new Promise((resolve) => setTimeout(resolve, 500 * (attempt + 1)));
        continue;
      } finally {
        clearTimeout(timer);
      }
      const file = document.createElement("a");
      file.href = URL.createObjectURL(blob);
      file.download = name.split("/").pop();
      file.click();
      setTimeout(() => URL.revokeObjectURL(file.href), 60000);
      return;
    }
  } catch {
    error.textContent = "Не удалось скачать " + name + ". Проверьте соединение и повторите.";
  } finally {
    a.textContent = name;
    a.removeAttribute("aria-busy");
  }
}
async function detail(r, retries = 60, previous = null) {
  const x = await api(r ? "review?id=" + r.id : "example"),
    p = r && project(r.pid);
  const path = (n) => (r ? "file?id=" + r.id + "&name=" + n : "examplefile?name=" + n);
  let names = Object.keys(x.cameras),
    data = x.events;
  if (previous && (!dialog.open || dialog.firstElementChild !== previous)) return;
  const has = names.length;
  const pending =
    r &&
    D.mode !== "demo" &&
    ["review", "done"].includes(r.status) &&
    !has &&
    (x.status === "pending" || (x.status === "none" && !r.error));
  const actions = r
    ? (admin && ["done", "review"].includes(r.status) && r.mode != "sim"
        ? btn("judge", r.status == "done" ? "Исправить баллы" : "Оценить", "", r.id)
        : "") +
      (!admin && p && r.mode == "sim" ? btn("replay", "Повторить с тем же seed", "", r.id) : "") +
      sendButton(r) +
      (r.sourceSim ? btn("detail", "Isaac Sim № " + r.sourceSim, "", r.sourceSim) : "") +
      (p ? link("project?id=" + p.id, "Проект ZIP") : "")
    : "";
  modal(
    r ? "Попытка № " + r.id : "Isaac Sim · пример разбора",
    (r
      ? describe(r) +
        (r.revision ? `<small>Winter · ${esc(r.revision)}</small>` : "") +
        `<p>${statuses[r.status]} ${r.score == null ? "" : "· " + scoreLabel(r)} ${r.mode == "sim" ? "· seed " + r.seed : ""} ${esc(r.note || r.error || r.message)}</p>`
      : "<p>TestSim · подарки · seed 5 · 0/7 · удержание HOME</p>") +
      `<div class="row">${actions}</div>` +
      (has
        ? `<div class="videos">${names.map((k) => `<div><video muted playsinline preload="auto" src="${path("video/" + k + ".mp4")}"></video><span class="osd">${cams[k]}</span></div>`).join("")}</div>`
        : pending
          ? retries
            ? "<p>Готовим видео. Запись появится здесь автоматически.</p>"
            : "<p>Запись ещё не готова. Откройте попытку позже.</p>"
          : x.status == "failed"
            ? "<p>Ошибка выгрузки видео</p>"
            : "") +
      (has || data.length
        ? `<div class="row scrub"><button id="play">${icon("play")}</button><input id="seek" class="flex" type="range" min="0" step="0.001" value="0"><b id="stamp"></b></div><div id="trace"></div>`
        : "") +
      `<div class="row files">${x.files.map((n) => link(path(n) + "&download=1", n)).join("")}</div>`,
    true,
  );
  dialog.querySelector(".files").addEventListener("click", saveLog);
  if (pending && retries) {
    const current = dialog.firstElementChild;
    liveTimer = setTimeout(() => detail(r, retries - 1, current).catch(err), 1500);
  }
  if (r && p) {
    // The video export may replace this dialog while its log is still in flight.
    const files = dialog.querySelector(".files");
    api("recent?id=" + r.id)
      .then((m) => {
        if (m.log && files.isConnected)
          files.insertAdjacentHTML("beforebegin", "<pre>" + esc(m.log) + "</pre>");
      })
      .catch((e) => {
        if (files.isConnected) err(e);
      });
  }
  if (!$("#seek")) return;
  const video = $$("video"),
    seek = $("#seek"),
    state = data.filter((e) => e[1]),
    commands = data.filter((e) => e[4]);
  const end = Math.max(0.01, ...names.map((k) => x.cameras[k].at(-1) - x.epoch), data.at(-1)?.[0] || 0);
  seek.max = end;
  let play = false,
    last = 0;
  const index = (arr, t, field = false) => {
    let l = 0,
      h = arr.length;
    while (l < h) {
      let m = (l + h) >> 1;
      if ((field ? arr[m][0] : arr[m]) <= t) l = m + 1;
      else h = m;
    }
    return Math.max(0, l - 1);
  };
  if (state.length) {
    $("#trace").innerHTML =
      `<h3>Суставы и раскрытие захвата</h3><canvas width="1120" height="180"></canvas><small id="value"></small><small id="goal"></small><div class="errors"></div>`;
    let errors = data.filter((e) => e[3]);
    if (errors.length) {
      $(".errors").innerHTML = errors
        .slice(0, 100)
        .map((e) => `<button data-time="${e[0]}">${e[0].toFixed(2)} с · ${esc(e[3])}</button>`)
        .join("");
      $$("[data-time]").forEach((b) => (b.onclick = () => draw(+b.dataset.time)));
    }
    $("canvas").onclick = (e) => draw((end * e.offsetX) / e.target.clientWidth);
  }
  function draw(t) {
    if (!$("#seek")) return;
    t = Math.min(end, Math.max(0, t));
    seek.value = t;
    $("#stamp").textContent = t.toFixed(2) + " / " + end.toFixed(2) + " с";
    video.forEach((v, j) => {
      const a = x.cameras[names[j]],
        k = index(a, x.epoch + t);
      if (v.readyState > 0 && !v.seeking && Math.abs(v.currentTime - k / 15) > 0.025)
        v.currentTime = k / 15;
    });
    if (!state.length) return;
    let c = $("canvas").getContext("2d");
    c.clearRect(0, 0, 1120, 180);
    for (let k = 0; k < 7; k++) {
      c.strokeStyle = ["#2359c8", "#178373", "#d77813", "#7422bf", "#df5353", "#43758c", "#313a45"][k];
      c.lineWidth = 2;
      c.beginPath();
      let step = Math.max(1, Math.floor(state.length / 1500));
      for (let i = 0; i < state.length; i += step) {
        const row = state[i];
        c.lineTo((row[0] / end) * 1120, k == 6 ? 170 - row[2] * 1100 : 90 - row[1][k] * 13);
      }
      c.stroke();
    }
    c.fillRect((t / end) * 1118, 0, 2, 180);
    const a = state[index(state, t, true)],
      g = commands[index(commands, t, true)];
    $("#value").textContent =
      "Факт · " +
      a[1].map((v, i) => "J" + (i + 1) + " " + ((v * 180) / Math.PI).toFixed(1) + "°").join(" · ") +
      " · " +
      (a[2] * 1000).toFixed(1) +
      " мм";
    if (g)
      $("#goal").textContent =
        "Цель · " +
        g[4].map((v) => ((v * 180) / Math.PI).toFixed(1) + "°").join(" · ") +
        " · " +
        (g[5] * 1000).toFixed(1) +
        " мм";
  }
  video.forEach((v) => {
    v.onseeked = () => {
      if (!play && seek.isConnected) draw(+seek.value);
    };
  });
  seek.oninput = () => draw(+seek.value);
  const frame = (now) => {
    if (!play || !seek.isConnected) return;
    if (now - last >= 50) {
      draw(+seek.value + (now - last) / 1000);
      last = now;
      if (+seek.value >= end - 0.001) {
        play = false;
        $("#play").innerHTML = icon("play");
        return;
      }
    }
    requestAnimationFrame(frame);
  };
  $("#play").onclick = () => {
    play = !play;
    $("#play").innerHTML = icon(play ? "pause" : "play");
    if (play) {
      if (+seek.value >= end - 0.001) draw(0);
      last = performance.now();
      requestAnimationFrame(frame);
    }
  };
  draw(0);
}
setInterval(tick, 500);
setInterval(() => {
  if (admin && D?.feed && $("#live") && $("#live").complete && !document.hidden) {
    let el = $("#live");
    el.src = "frame?cam=" + cam + "&t=" + Date.now();
  }
}, 260);
let refreshing = false;
setInterval(async () => {
  if (!D || busy || refreshing) return;
  refreshing = true;
  try {
    await refresh();
  } catch (e) {
    document.body.classList.add("lost");
  } finally {
    refreshing = false;
  }
}, 1500);
refresh(true).catch((e) => {
  if (!$("form")) err(e);
});
