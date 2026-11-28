/* Eval review: a judge run shown the way students see the chat. Every
 * case (one question, or a conversation) is a session in the sidebar;
 * its answers render with render.js, chips and all, each followed by the
 * judge's verdict and Ali's own on it: "judge right" or "judge wrong",
 * with a note, kept across runs (Denied lists every "judge wrong").
 * Data: /admin/evals and /admin/eval-reviews (admin only). A run still
 * being written fills in every few seconds (refresh). */

document.documentElement.dataset.theme = localStorage.getItem("theme") ||
  (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");

const messagesEl = document.getElementById("messages");
const listEl = document.getElementById("conversation-list");
const runSelect = document.getElementById("run-select");
const summaryEl = document.getElementById("run-summary");
let cases = [];
let filter = "all";
let current = null;
let shownTurns = 0; // of the run on screen, to tell when it has grown
let denials = []; // every "judge wrong" across runs, for the Denied filter
let canRerun = false; // the server can run a case again (Ali's machine)
let shownAttempt = -1; // -1 the run's own answer, LIVE the run in progress, else an attempt
const LIVE = -2;
let live = null; // the live view on screen: its case and, per turn, its bubbles
let shownState = ""; // of the case on screen, to tell when a refresh changed it

const failed = (item) => item.turns.some((turn) => !turn.passed);
const caseState = (item) =>
  `${item.turns.length}|${(item.attempts || []).length}|${item.running}|${(item.live || []).length}`;
const denied = (item) => item.turns.some((turn) => turn.review?.verdict === "deny");
// cases are fetched anew on every refresh: this finds the one being read
const keyOf = (item) => `${item.suite}|${item.category}|${item.description}|${item.turns[0]?.query}`;
const runDate = (run) => run.replace("T", " ").replace(/-(\d\d)-(\d\d)$/, ":$1:$2");

// short enough for the sidebar's select: no seconds, no "passed"
function runLabel(run) {
  return `${runDate(run.run).slice(0, 16)} · ${run.turns - run.failed}/${run.turns}`;
}

messagesEl.addEventListener("mouseover", (event) => {
  const chip = event.target.closest(".source-chip");
  if (chip?.dataset.title) showChipCard(chip);
});
messagesEl.addEventListener("mouseout", (event) => {
  if (event.target.closest(".source-chip")) chipCard.hidden = true;
});

function say(text) {
  const empty = document.createElement("div");
  empty.id = "empty-state";
  const p = document.createElement("p");
  p.textContent = text;
  empty.appendChild(p);
  messagesEl.replaceChildren(empty);
}

// first load, and every few seconds after: new runs join the list, and
// the run on screen reloads when it has grown
async function loadRuns() {
  const response = await fetch("/admin/evals").catch(() => null);
  if (!response || !response.ok) {
    if (!runSelect.options.length) say("Not authorized: sign in on the main page with an admin account.");
    return;
  }
  const { runs, can_rerun } = await response.json();
  canRerun = can_rerun;
  if (!runs.length) {
    say("No judge runs yet. Run the judge suites; each run lands here.");
    return;
  }
  const selected = runSelect.value || runs[0].run;
  runSelect.replaceChildren(...runs.map((run) => {
    const option = document.createElement("option");
    option.value = run.run;
    option.textContent = runLabel(run);
    return option;
  }));
  runSelect.value = selected;
  const onScreen = runs.find((run) => run.run === selected);
  // a case being run again finishes without the run's own count changing
  if (onScreen && (onScreen.turns !== shownTurns || cases.some((item) => item.running))) {
    loadRun(selected, { keep: true });
  }
}

async function loadRun(run, { keep = false } = {}) {
  const response = await fetch(`/admin/evals/${run}`).catch(() => null);
  if (!response || !response.ok) {
    say("Could not load this run.");
    return;
  }
  const reading = keep && current ? keyOf(current) : null;
  const wasRunning = Boolean(keep && current?.running);
  cases = (await response.json()).cases;
  const turns = cases.flatMap((item) => item.turns);
  shownTurns = turns.length;
  const passed = turns.filter((turn) => turn.passed).length;
  summaryEl.textContent = `${passed}/${turns.length} messages passed · `
    + `${cases.filter(failed).length} of ${cases.length} cases with a failure`;
  const same = reading && cases.find((item) => keyOf(item) === reading);
  if (!same) shownAttempt = -1;
  // a case run again just finished: show the new attempt
  else if (wasRunning && !same.running) shownAttempt = (same.attempts || []).length - 1;
  current = same || cases.find(failed) || cases[0] || null;
  if (!same && current?.running) shownAttempt = LIVE;
  renderList();
  // a live view only takes the new steps: drawing it anew would restart
  // the answers streaming in
  if (same && shownAttempt === LIVE && same.running && live?.sessionId === same.session_id) {
    applyLive(same.live || []);
    return;
  }
  // a refresh leaves the case being read alone: no jump to the top
  if (!same || caseState(same) !== shownState) renderCase();
}

async function loadDenials() {
  const response = await fetch("/admin/eval-reviews?verdict=deny").catch(() => null);
  denials = response?.ok ? (await response.json()).reviews : [];
}

function listRow(text, status, active, onClick, extra = "") {
  const row = document.createElement("div");
  row.className = "conversation-item" + (active ? " active" : "");
  const dot = document.createElement("span");
  dot.className = `status ${status}`;
  const title = document.createElement("span");
  title.className = "title";
  title.textContent = text;
  row.append(dot, title);
  if (extra) {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = extra;
    row.appendChild(tag);
  }
  row.addEventListener("click", onClick);
  return row;
}

function groupHeader(label) {
  const header = document.createElement("div");
  header.className = "conversation-group";
  header.textContent = label;
  listEl.appendChild(header);
}

function renderList() {
  listEl.replaceChildren();
  if (filter === "denied") {
    if (!denials.length) groupHeader("No denials yet");
    else groupHeader("Judge wrong, all runs");
    for (const item of denials) {
      const active = current && item.run === runSelect.value && item.session_id === current.session_id;
      listEl.appendChild(listRow(item.query, item.passed ? "pass" : "fail", active,
                                 () => openCase(item.run, item.session_id, item.turn),
                                 runDate(item.run).slice(5, 10)));
    }
    return;
  }
  const groups = [["Conversations", "conversation"], ["Single questions", "single"]];
  for (const [label, suite] of groups) {
    const shown = cases.filter((item) => (item.suite || "single") === suite
                                         && (filter === "all" || failed(item)));
    if (!shown.length) continue;
    groupHeader(label);
    for (const item of shown) {
      const attempts = item.attempts || [];
      const tags = [denied(item) ? "denied" : "",
                    attempts.length ? `rerun ${attempts.filter((a) => !failed(a)).length}/${attempts.length} passed` : "",
                    item.running ? "running" : ""].filter(Boolean).join(" · ");
      const row = listRow(item.turns.length > 1 ? item.description : item.turns[0].query,
                          failed(item) ? "fail" : "pass", item === current, () => {
                            current = item;
                            shownAttempt = -1;
                            renderList();
                            renderCase();
                          }, tags);
      row.title = `${item.category}: ${item.description}`;
      listEl.appendChild(row);
    }
  }
}

// a denial from another run: switch to it, then to the case and message
async function openCase(run, sessionId, turn) {
  if (run !== runSelect.value) {
    runSelect.value = run;
    await loadRun(run);
  }
  // a denial on an attempt opens that attempt
  current = cases.find((item) => item.session_id === sessionId
                       || (item.attempts || []).some((a) => a.session_id === sessionId)) || current;
  shownAttempt = (current.attempts || []).findIndex((a) => a.session_id === sessionId);
  renderList();
  renderCase();
  document.querySelectorAll(".message.bot")[turn]?.scrollIntoView({ block: "center" });
}

function block(parent, heading, text, tag = "p") {
  if (!text) return;
  const section = document.createElement("div");
  const h = document.createElement("h3");
  h.textContent = heading;
  const body = document.createElement(tag);
  body.textContent = text;
  section.append(h, body);
  parent.appendChild(section);
}

// one verdict per message, the latest kept; the run and case are taken
// at click time, so a refresh in between can't send it to another case
async function saveReview(turn, index, verdict, note, sessionId) {
  const run = runSelect.value;
  const response = await fetch(`/admin/evals/${run}/reviews`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, turn: index, verdict, note }),
  }).catch(() => null);
  if (!response?.ok) return false;
  if (verdict) turn.review = { verdict, note };
  else delete turn.review;
  await loadDenials();
  renderList();
  return true;
}

const VERDICT_TAGS = { confirm: "judge right", deny: "judge wrong" };

function badgeText(turn) {
  const tag = VERDICT_TAGS[turn.review?.verdict];
  return (turn.passed ? "Passed" : "Failed") + (tag ? ` · ${tag}` : "");
}

// a verdict on the judge's verdict, so it sits in the judge's panel, under
// its reasoning, not on the message beside the answer
function reviewControls(turn, index, badge, details, place, sessionId) {
  const noteBox = document.createElement("div");
  noteBox.className = "note";
  const heading = document.createElement("h3");
  heading.textContent = "Your verdict on the judge";
  const choices = document.createElement("div");
  choices.className = "choices";
  const buttons = [["confirm", "Judge right"], ["deny", "Judge wrong"]].map(([verdict, label]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `review-button ${verdict}`;
    button.textContent = label;
    button.dataset.verdict = verdict;
    choices.appendChild(button);
    return button;
  });
  const paint = () => {
    buttons.forEach((button) =>
      button.classList.toggle("active", turn.review?.verdict === button.dataset.verdict));
    badge.textContent = badgeText(turn);
  };
  const note = document.createElement("textarea");
  note.rows = 2;
  note.maxLength = 2000;
  note.placeholder = "Why: the fact is in the data, the expectation is too strict…";
  note.value = turn.review?.note || "";
  const save = document.createElement("button");
  save.type = "button";
  save.className = "review-button";
  save.textContent = "Save note";
  const saved = document.createElement("span");
  saved.className = "saved";
  noteBox.append(heading, choices, note, save, saved);
  details.insertBefore(noteBox, place);

  const flash = (text) => {
    saved.textContent = text;
    setTimeout(() => { saved.textContent = ""; }, 1500);
  };
  for (const button of buttons) {
    button.addEventListener("click", async () => {
      // the same button again takes the verdict back
      const verdict = turn.review?.verdict === button.dataset.verdict ? null : button.dataset.verdict;
      if (await saveReview(turn, index, verdict, note.value, sessionId)) paint();
      if (verdict === "deny") note.focus();
    });
  }
  save.addEventListener("click", async () => {
    if (!turn.review?.verdict) {
      flash("Pick judge right or wrong first");
      return;
    }
    if (await saveReview(turn, index, turn.review.verdict, note.value, sessionId)) flash("Saved");
  });
  paint();
}

function renderCase() {
  if (!current) {
    say("No cases in this run.");
    return;
  }
  messagesEl.replaceChildren();
  shownState = caseState(current);
  const header = document.createElement("div");
  header.className = "case-header";
  const title = document.createElement("span");
  title.textContent = `${current.category} · ${current.description}`;
  header.appendChild(title);
  if (canRerun && failed(current)) header.appendChild(rerunButton(current));
  messagesEl.appendChild(header);
  const attempts = current.attempts || [];
  if (shownAttempt === LIVE && !current.running) shownAttempt = -1;
  if (attempts.length || current.running) messagesEl.appendChild(attemptTabs(current, attempts));
  if (shownAttempt === LIVE) {
    live = { sessionId: current.session_id, turns: [], note: null };
    applyLive(current.live || []);
    return;
  }
  live = null;
  const shown = attempts[shownAttempt] || current;
  shown.turns.forEach((turn, index) => {
    const user = document.createElement("div");
    user.className = "message user";
    setBubbleText(user, "user", turn.query);
    const bot = document.createElement("div");
    bot.className = "message bot";
    setBubbleText(bot, "bot", turn.response, turn.sources);

    const row = document.createElement("div");
    row.className = "msg-actions";
    const verdict = document.createElement("button");
    verdict.type = "button";
    verdict.className = `verdict ${turn.passed ? "pass" : "fail"}`;
    verdict.textContent = badgeText(turn);
    verdict.title = "The judge's reasoning, and your verdict on it";
    row.appendChild(verdict);

    const details = document.createElement("div");
    details.className = "verdict-details";
    // a failure, or a message already disputed, opens with its reasons
    details.hidden = turn.passed && turn.review?.verdict !== "deny";
    block(details, "Expected", turn.expected);
    block(details, "Judge", turn.reasoning);
    block(details, "Cited chunks", turn.cited_reference, "pre");
    verdict.addEventListener("click", () => { details.hidden = !details.hidden; });
    // under the judge's reasoning, before the chunks
    if (shown.session_id) {
      reviewControls(turn, index, verdict, details, details.querySelector("pre")?.parentElement || null,
                     shown.session_id);
    }

    messagesEl.append(user, bot, row, details);
  });
  messagesEl.scrollTo({ top: 0, behavior: "instant" });
}

// the case once more, in the background: the next refreshes show it as
// running, then as an attempt beside the run's own answer
function rerunButton(item) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "rerun";
  button.textContent = item.running ? "Running…" : "Run again";
  button.disabled = Boolean(item.running);
  button.addEventListener("click", async () => {
    button.disabled = true;
    button.textContent = "Running…";
    const response = await fetch(`/admin/evals/${runSelect.value}/rerun`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: item.session_id }),
    }).catch(() => null);
    if (response?.ok || response?.status === 409) {
      item.running = true; // the refresh reloads while anything runs
      item.live = [{ step: "started", at: localTime() }];
      shownAttempt = LIVE;
      renderList();
      renderCase();
    } else {
      button.disabled = false;
      button.textContent = "Run again";
    }
  });
  return button;
}

// the run's own answer and every attempt since, one tab each
function attemptTabs(item, attempts) {
  const tabs = document.createElement("div");
  tabs.className = "attempts";
  const choices = [[-1, "This run", item], ...attempts.map((a, i) => [i, a.at?.slice(11, 16) || `#${i + 1}`, a])];
  for (const [index, label, record] of choices) {
    const tab = document.createElement("button");
    tab.type = "button";
    tab.className = `attempt ${failed(record) ? "fail" : "pass"}` + (index === shownAttempt ? " active" : "");
    tab.textContent = `${label} · ${failed(record) ? "failed" : "passed"}`;
    tab.addEventListener("click", () => {
      shownAttempt = index;
      renderCase();
    });
    tabs.appendChild(tab);
  }
  if (item.running) {
    const tab = document.createElement("button");
    tab.type = "button";
    tab.className = "attempt live" + (shownAttempt === LIVE ? " active" : "");
    const started = (item.live || []).find((event) => event.step === "started");
    tab.append("Running · ");
    tab.appendChild(elapsedClock(started?.at));
    tab.addEventListener("click", () => {
      shownAttempt = LIVE;
      renderCase();
    });
    tabs.appendChild(tab);
  }
  return tabs;
}

// local time as the server and the tests write it: 2026-11-29T00:12:03
function localTime() {
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}T`
    + `${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;
}

// m:ss since `start`, ticking every second (tick below): it moving says
// the run is alive even while a step takes long
function elapsedClock(start) {
  const clock = document.createElement("span");
  clock.className = "elapsed";
  clock.dataset.start = start || localTime();
  tick(clock);
  return clock;
}

function tick(clock) {
  const seconds = Math.max(0, Math.round((Date.now() - new Date(clock.dataset.start)) / 1000));
  clock.textContent = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

// the run in progress, from the steps its test reports: each question as
// asked, its answer streaming in (the chat's waiting cursor until the first
// piece), then the judge's verdict. Polled twice a second; the text is
// revealed at a steady pace as in the chat, so the pieces don't jump in
function applyLive(events) {
  if (!live) return;
  const steps = [];
  for (const event of events) {
    if (event.turn === undefined) continue;
    const step = steps[event.turn] || (steps[event.turn] = { text: "" });
    if (event.step === "asking") step.query = event.query;
    if (event.step === "delta") step.text += event.text;
    if (event.step === "answered") step.final = { response: event.response, sources: event.sources };
    if (event.step === "judged") Object.assign(step, { judged: true, passed: event.passed,
                                                       reasoning: event.reasoning });
  }
  if (!steps.length && !live.note) {
    live.note = document.createElement("div");
    live.note.className = "case-header";
    live.note.textContent = "Starting: pytest loads the suite, then asks the first question…";
    messagesEl.appendChild(live.note);
  }
  if (steps.length && live.note) {
    live.note.remove();
    live.note = null;
  }
  steps.forEach((step, index) => {
    if (!step) return;
    let turn = live.turns[index];
    if (!turn) {
      turn = live.turns[index] = { shown: 0, done: false };
      turn.user = document.createElement("div");
      turn.user.className = "message user";
      turn.bot = document.createElement("div");
      turn.bot.className = "message bot pending writing";
      turn.bot.dataset.stage = "Answering";
      const row = document.createElement("div");
      row.className = "msg-actions";
      turn.status = document.createElement("span");
      row.appendChild(turn.status);
      messagesEl.append(turn.user, turn.bot, row);
    }
    setBubbleText(turn.user, "user", step.query || "");
    // the checked answer replaces the model's once it is in
    turn.target = step.final ? step.final.response : step.text;
    turn.final = step.final || null;
    if (step.judged) {
      turn.status.className = `verdict ${step.passed ? "pass" : "fail"}`;
      turn.status.textContent = step.passed ? "Passed" : "Failed";
      turn.status.title = step.reasoning || "";
    } else if (step.final) {
      turn.status.className = "verdict judging";
      turn.status.textContent = "Judging…";
    }
  });
}

// the chat's reveal: a few characters every 24 ms, faster with a backlog
setInterval(() => {
  if (!live) return;
  const follow = messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight < 80;
  let moved = false;
  for (const turn of live.turns) {
    if (!turn || turn.done || !turn.target) continue;
    if (turn.shown < turn.target.length) {
      const backlog = turn.target.length - turn.shown;
      turn.shown += Math.max(2, Math.round(backlog / 15));
      turn.bot.classList.remove("pending", "writing");
      setBubbleText(turn.bot, "bot", turn.target.slice(0, turn.shown));
      moved = true;
    } else if (turn.final) {
      setBubbleText(turn.bot, "bot", turn.final.response, turn.final.sources); // chips now
      turn.done = true;
      moved = true;
    }
  }
  if (moved && follow) messagesEl.scrollTop = messagesEl.scrollHeight;
}, 24);

// the case on screen, while it runs again: its steps twice a second; done,
// the whole run once, for the new attempt
async function pollLive() {
  if (document.hidden || !live || shownAttempt !== LIVE || !current?.running) return;
  const params = new URLSearchParams({ session_id: current.session_id });
  const response = await fetch(`/admin/evals/${runSelect.value}/live?${params}`).catch(() => null);
  if (!response?.ok || !live) return;
  const data = await response.json();
  if (data.running) {
    current.live = data.live;
    applyLive(data.live);
  } else {
    loadRun(runSelect.value, { keep: true });
  }
}

runSelect.addEventListener("change", () => {
  current = null;
  shownAttempt = -1;
  loadRun(runSelect.value);
});
document.querySelectorAll("#filters button").forEach((button) => {
  button.addEventListener("click", async () => {
    document.querySelectorAll("#filters button").forEach((other) =>
      other.classList.toggle("active", other === button));
    filter = button.dataset.filter;
    if (filter === "denied") await loadDenials();
    renderList();
  });
});

loadRuns();
setInterval(() => { if (!document.hidden) loadRuns(); }, 5000);
// while a case runs again: its steps twice a second, its clock every second
setInterval(pollLive, 500);
setInterval(() => document.querySelectorAll(".elapsed").forEach(tick), 1000);
