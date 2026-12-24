// Roster details are loaded only for the operator. No codes in the polling endpoint.
let roster, searchText = "", selectedGroup = "*", draft, formVersion;
const teamAction = (action, text, key = "", cls = "") =>
  btn("teams-" + action, text, cls, esc(key));
const teamOptions = (selected = "") => roster.teams.map(t =>
  `<option value="${esc(t)}" ${t === selected ? "selected" : ""}>${esc(t)}</option>`).join("");
const teamForm = (id, body, submit) =>
  `<form id="teams-${id}" class="stack">${body}<button class="primary">${submit}</button></form>`;

async function syncTeams() {
  const update = await api("roster");
  if (D && (!roster || roster.version <= update.version)) roster = update;
}

function teamsPage() {
  if (!roster) return "";
  const n = roster.members.length, free = roster.members.filter(m => !m.team).length;
  return `<section class="registration">
   <div class="heading row spread"><div><h1>Команды</h1>
   <small>Команд ${roster.teams.length} · Участников ${n} · Без команды ${free}</small></div>
   <div class="row">${teamAction("import","Импорт CSV")}${teamAction("create","Создать команду")}
   ${teamAction("person","+ Участник")}${teamAction("split","Распределить","","primary")}</div></div>
   <div class="row roster-search"><input type="search" id="rosterQuery" placeholder="Поиск по имени, контакту или команде" aria-label="Поиск участников" value="${esc(searchText)}">
   <select id="rosterFilter" aria-label="Показать команду"><option value="*">Все команды</option>
   <option value="" ${selectedGroup === "" ? "selected" : ""}>Без команды</option>${teamOptions(selectedGroup)}</select></div>
   <div id="rosterList" class="stack">${teamRows()}</div>
   <p class="roster-hint">У команды общий вход. При переводе участника в другую команду смените код прежней команды и раздайте новый оставшимся участникам.</p>
   </section>`;
}

function teamRows() {
  const q = searchText.trim().toLowerCase();
  const includes = text => text.toLowerCase().includes(q);
  const groups = new Map(["", ...roster.teams].map(name => [name, []]));
  for (const m of roster.members) groups.get(m.team).push(m);
  const rows = [];
  for (const [name, members] of groups) {
    if (selectedGroup !== "*" && selectedGroup !== name) continue;
    if (!name && !members.length && selectedGroup !== "") continue;
    const visible = includes(name) ? members : members.filter(m => includes(m.name + " " + m.contact));
    if (!visible.length && !includes(name)) continue;
    const issued = roster.issued.includes(name);
    rows.push(`<article class="card pad roster-group ${!name ? "unassigned" : ""}">
      <div class="row spread"><h2>${esc(name || "Без команды")} <span class="count">${members.length}</span></h2>
      <div class="row">${name ? (issued ? teamAction("invite","Приглашение и QR",name) :
      "<small>Прежний код</small>") + teamAction("rotate",issued ? "Сменить код" : "Выдать короткий код",name) : ""}
      ${teamAction("person","Добавить", name)}</div></div>
      <div class="roster-people">${visible.map(m => `<button type="button" data-a="teams-edit" data-id="${m.key}" title="Изменить состав"><span>${esc(m.name)}${m.contact ? `<small>${esc(m.contact)}</small>` : ""}</span>${icon("next")}</button>`).join("") ||
      "<small>Пока нет участников</small>"}</div></article>`);
  }
  return rows.join("") || empty(q ? "Никого не нашли" : "Добавьте участника или импортируйте CSV.");
}

document.addEventListener("input", e => {
  if (e.target.id === "rosterQuery") {
    searchText = e.target.value;
    $("#rosterList").innerHTML = teamRows();
  }
});
document.addEventListener("change", e => {
  if (e.target.id === "rosterFilter") {
    selectedGroup = e.target.value;
    $("#rosterList").innerHTML = teamRows();
  }
});

async function invite(name) {
  const query = "?team=" + encodeURIComponent(name);
  const {code, url} = await api("invite" + query);
  const text = [`Ваша команда — ${name}`,
    ...(url ? ["Подключитесь к локальной сети стенда.", "Кабинет участника — " + url] : []),
    "Код команды — " + code,
    "Репозиторий — https://github.com/AnanasClassic/ysda-winter-hackathon"].join("\n");
  modal("Приглашение · " + esc(name), `<div class="invite stack">
    ${url ? `<img alt="QR для входа команды" width="216" height="216" src="qr${esc(query)}">
    <small>QR открывает кабинет с заполненным кодом. Показывайте только своей команде.</small>` :
    "<small>Включите HTTPS для участников, чтобы добавить адрес и QR.</small>"}
    <strong id="shortCode">${esc(code)}</strong>
    ${teamAction("copy","Копировать код","shortCode")}
    <textarea id="inviteText" aria-label="Приглашение" rows="6" readonly>${esc(text)}</textarea>
    ${teamAction("copy","Скопировать приглашение","inviteText","primary")}
    </div>`);
}

function showSplit() {
  const free = roster.members.filter(m => !m.team).length;
  const count = Math.ceil(free / 4);
  modal("Распределить участников",teamForm("split",`
    <p>Без команды · ${free}. Распределим их случайно, начиная с самых маленьких команд.</p>
    <div class="row"><label class="flex">Новых команд<input name="new" type="number" min="0" max="300" required value="${count}"></label>
    <label class="flex">Название до номера<input name="prefix" maxlength="40" value="Команда"></label></div>
    ${roster.teams.length ? `<fieldset><legend>Также использовать существующие</legend>
     ${roster.teams.map((t,i) => `<label class="roster-option"><input type="checkbox" name="target" value="${i}">${esc(t)} · ${roster.members.filter(m => m.team === t).length}</label>`).join("")}</fieldset>
     ${checkbox("reshuffle","Перемешать и участников выбранных команд",false)}
     <small>У остальных команд состав сохранится. Распределение не меняет коды доступа.</small>` : ""}`,
    "Предпросмотр"));
}

function showImport() {
  const example = "\uFEFFИмя;Контакт;Команда\r\nАнна;@anna;Север\r\nИлья;;\r\n;;Восток\r\n";
  const href = URL.createObjectURL(new Blob([example],{type:"text/csv;charset=utf-8"}));
  modal("Импорт CSV",teamForm("import",`<p>CSV в UTF-8. Разделитель — запятая, точка с запятой или табуляция. Достаточно столбца «Имя».</p>
   <p>Контакт и команда необязательны. Новые команды создадим автоматически. Строка только с названием создаёт пустую команду.</p>
   <a href="${href}" download="winter-teams.csv">Скачать шаблон CSV</a>
   <label>Список участников<input type="file" name="csv" required accept=".csv,text/csv"></label>`, "Предпросмотр"));
  dialog.addEventListener("close",()=>URL.revokeObjectURL(href),{once:true});
}

async function preview(plan) {
  const {added,changes,skipped} = await api("action",{op:"preview", plan});
  draft = plan;
  const split = plan.op === "distribute";
  const groups = new Map(added.map(t => [t,[]]));
  const moved = new Map(changes.map(m => [m.key,m]));
  for (const m of changes) {
    if (!groups.has(m.team)) groups.set(m.team,[]);
    groups.get(m.team).push(m);
  }
  if (split) {
    for (const t of plan.targets) if (!groups.has(t)) groups.set(t,[]);
    for (const m of roster.members)
      if (groups.has(m.team) && !moved.has(m.key)) groups.get(m.team).push(m);
  }
  modal(split ? "Проверка составов" : "Проверка импорта",`<div class="stack"><p>Участников ${changes.length} · Новых команд ${added.length}${skipped ? " · Пропущено повторов " + skipped : ""}</p>
   <div class="preview-groups">${Array.from(groups,([t,people]) =>
     `<section><b>${esc(t || "Без команды")} · ${people.length}</b><p>${people.map(m => esc(m.name + (m.contact ? " ("+m.contact+")" : ""))).join(", ")}</p></section>`).join("")}</div>
   <div class="row spread">${teamAction(split ? "split" : "import","Назад")}
   ${split ? teamAction("shuffle","Перемешать") : ""}
   ${changes.length || added.length ? teamAction("confirm",split ? "Сохранить составы" : "Импортировать","","primary") : ""}</div></div>`, true);
}

function seedText() {
  return crypto.getRandomValues(new Uint32Array(2)).join("-");
}
async function teamsClick(a, key) {
  if (a === "copy") {
    const node = document.getElementById(key);
    try {
      await navigator.clipboard.writeText(node.value || node.textContent);
      const b = dialog.querySelector('button[data-id="'+key+'"]');
      const old = b.textContent;
      b.textContent = "Скопировано";
      setTimeout(()=>b.textContent=old,1400);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(node);
      const sel = getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      node.select?.();
      err(Error("Скопируйте выделенный текст вручную"));
    }
    return;
  }
  if (a === "invite") return invite(key);
  if (a === "confirm") {
    if (await act(draft.op,draft,"Составы сохранены")) {
      draft = null;
      selectedGroup = "*";
      searchText = "";
      render();
    }
    return;
  }
  if (a === "shuffle") return preview({...draft,seed:seedText()});
  if (a === "password") {
    modal("Пароль оператора",teamForm("password",`
    <label>${D.passwordSet ? "Действующий пароль" : "Код оператора из запуска"}<input name="code" type="password" autocomplete="current-password" required></label>
    <label>Новый пароль · от 8 символов<input name="password" type="password" autocomplete="new-password" minlength="8" maxlength="128" required></label>
    <label>Повторите пароль<input name="repeat" type="password" autocomplete="new-password" required></label>
    ${checkbox("remember","Запомнить на этом компьютере на 30 дней",true)}
    <small>Остальным операторам потребуется войти заново.</small>`,"Сохранить пароль"));
    return;
  }
  if (a === "remove") {
    modal("Убрать участника?",teamForm("removeMember",`<input type="hidden" name="key" value="${esc(key)}"><p>Участник исчезнет из списка. Общий код команды останется прежним.</p>`,"Убрать из списка"));
    return;
  }
  formVersion = roster.version;
  if (a === "split") return showSplit();
  if (a === "import") return showImport();
  if (a === "create") {
    modal("Новая команда",teamForm("create",'<label>Название команды<input name="name" maxlength="48" required></label>',"Создать"));
  } else if (a === "rotate") {
    modal("Сменить код · " + esc(key),teamForm("rotate",`<input type="hidden" name="team" value="${esc(key)}"><p>Старый код и QR перестанут действовать. Все устройства команды выйдут из кабинета. Проекты, попытки и очередь сохранятся.</p>`,"Выдать новый код"));
  } else if (a === "person" || a === "edit") {
    const m = a === "edit" ? roster.members.find(x=>x.key===key) : {team:key};
    modal(m.key ? "Изменить участника" : "Новый участник",teamForm("register",`
      <input type="hidden" name="key" value="${esc(m.key)}">
      <label>Имя<input name="name" value="${esc(m.name)}" maxlength="96" required></label>
      <label>Контакт · необязательно<input name="contact" value="${esc(m.contact)}" maxlength="120" placeholder="@telegram или почта"></label>
      <label>Команда<select name="team"><option value="">Без команды</option>${teamOptions(m.team)}</select></label>
      ${m.key ? teamAction("remove","Убрать из списка",m.key,"danger") : ""}`,"Сохранить"));
  }
}

async function teamsSubmit(op, data, fields) {
  if (op === "password") {
    if (fields.password !== fields.repeat) throw Error("Пароли не совпадают");
    await api("password",{code:fields.code,password:fields.password,remember:data.has("remember")});
    dialog.close();
    await refresh(true);
    toast("Пароль сохранён");
  } else if (op === "import") {
    if (fields.csv.size > 800000) throw Error("Файл больше 800 КБ");
    const csv = new TextDecoder("utf-8",{fatal:true}).decode(await fields.csv.arrayBuffer());
    await preview({op:"importCSV",csv,version:formVersion});
  } else if (op === "split") {
    await preview({op:"distribute",version:formVersion,seed:seedText(),new:+fields.new,
      prefix:fields.prefix,reshuffle:data.has("reshuffle"),
      targets:data.getAll("target").map(i=>roster.teams[i])});
  } else if (op === "create") {
    const response = await act("team",fields);
    if (response) await invite(response.team);
  } else {
    const response = await act(op,{...fields,version:formVersion},"Сохранено");
    if (response && op === "rotate") await invite(fields.team);
  }
}
