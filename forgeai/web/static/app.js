/* ForgeAI UI - vanilla JS, hash routing, no build step. */
"use strict";

const $view = document.getElementById("view");
const $tip = document.getElementById("tooltip");
const COLORS = ["bg-yellow", "bg-pink", "bg-blue", "bg-green", "bg-orange", "bg-violet"];
let pollTimer = null;

// ------------------------------------------------------------------ utils
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => (x === null || x === undefined ? "–" : `${Math.round(x * 100)}%`);
const enc = encodeURIComponent;

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `${res.status} ${res.statusText}`);
  return body;
}

function toast(msg) {
  const t = document.createElement("div");
  t.className = "toast"; t.setAttribute("role", "alert"); t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 6000);
}

function inline(s) {
  return s
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[\s(])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
}

/* Minimal markdown for the generated reports: headings, tables, lists, paragraphs. */
function md(src) {
  const lines = esc(src).split(/\r?\n/);
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const l = lines[i];
    if (/^#{1,4} /.test(l)) {
      const n = l.match(/^#+/)[0].length;
      out.push(`<h${n}>${inline(l.slice(n + 1))}</h${n}>`); i++; continue;
    }
    if (/^\s*\|/.test(l)) {
      const rows = [];
      while (i < lines.length && /^\s*\|/.test(lines[i])) rows.push(lines[i++]);
      const cells = (r) => r.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((c) => inline(c.trim().replace(/\\\|/g, "|")));
      const body = rows.filter((r) => !/^\s*\|[\s:|-]+\|\s*$/.test(r));
      const [head, ...rest] = body;
      out.push(`<div class="table-wrap"><table><thead><tr>${cells(head).map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${
        rest.map((r) => `<tr>${cells(r).map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
      continue;
    }
    if (/^\s*[-*] /.test(l)) {
      const items = [];
      while (i < lines.length && /^\s*[-*] /.test(lines[i])) {
        const nested = /^\s{2,}/.test(lines[i]);
        items.push(`<li${nested ? ' style="margin-left:1.2rem"' : ""}>${inline(lines[i].replace(/^\s*[-*] /, ""))}</li>`); i++;
      }
      out.push(`<ul>${items.join("")}</ul>`); continue;
    }
    if (/^```/.test(l)) {
      const code = []; i++;
      while (i < lines.length && !/^```/.test(lines[i])) code.push(lines[i++]);
      i++; out.push(`<pre>${code.join("\n")}</pre>`); continue;
    }
    if (l.trim() === "") { i++; continue; }
    const para = [];
    while (i < lines.length && lines[i].trim() !== "" && !/^(#|\s*\||\s*[-*] |```)/.test(lines[i])) para.push(lines[i++]);
    out.push(`<p>${inline(para.join(" "))}</p>`);
  }
  return out.join("\n");
}

function tipOn(el, html) {
  el.addEventListener("mouseenter", () => { $tip.innerHTML = html; $tip.hidden = false; });
  el.addEventListener("mousemove", (e) => {
    const x = Math.min(e.clientX + 14, window.innerWidth - $tip.offsetWidth - 8);
    $tip.style.left = `${x}px`; $tip.style.top = `${e.clientY + 14}px`;
  });
  el.addEventListener("mouseleave", () => { $tip.hidden = true; });
  el.addEventListener("focus", () => { $tip.innerHTML = html; $tip.hidden = false; const r = el.getBoundingClientRect(); $tip.style.left = `${r.left}px`; $tip.style.top = `${r.bottom + 8}px`; });
  el.addEventListener("blur", () => { $tip.hidden = true; });
}

// ------------------------------------------------------------------ chrome
async function health() {
  const el = document.getElementById("health");
  try {
    const h = await api("/api/health");
    document.body.classList.toggle("read-only", !!h.read_only);
    if (h.ok) { el.className = "pill pill-good"; el.textContent = "● models ready"; }
    else if (h.ollama) { el.className = "pill pill-warn"; el.textContent = "▲ models missing"; el.title = JSON.stringify(h.models); }
    else { el.className = "pill pill-bad"; el.textContent = "✕ model server offline"; el.title = "Set FORGE_OLLAMA_URL and restart forge ui"; }
  } catch { el.className = "pill pill-bad"; el.textContent = "✕ backend offline"; }
}

function theme(next) {
  const root = document.documentElement;
  const t = next ?? (localStorage.getItem("forge-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  root.dataset.theme = t;
  try { localStorage.setItem("forge-theme", t); } catch { /* private mode */ }
}
document.getElementById("theme").addEventListener("click", () => theme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

function setTab(name) {
  document.querySelectorAll(".tabs a").forEach((a) => a.classList.toggle("active", a.dataset.tab === name));
}

// ------------------------------------------------------------------ runs
async function viewRuns() {
  setTab("runs");
  const runs = await api("/api/runs");
  const card = (r, i) => `
    <a class="card link" href="#/run/${enc(r.id)}">
      <div class="card-head ${COLORS[i % COLORS.length]} row">
        <h3 style="margin:0">${esc(r.name)}</h3><span class="spacer"></span>
        ${r.scratch ? '<span class="pill pill-muted">scratch</span>' : '<span class="pill">demo</span>'}
        ${r.finished ? "" : '<span class="pill pill-warn">unfinished</span>'}
      </div>
      <div class="row" style="align-items:flex-end">
        <div><div class="kicker">holdout</div><div class="big">${r.holdout_total ? `${r.holdout_passed}/${r.holdout_total}` : "–"}</div></div>
        <span class="spacer"></span>
        <div style="text-align:right"><div class="kicker">overall</div><div><strong>${pct(r.baseline)}</strong> → <strong>${pct(r.final)}</strong></div>
        <div class="hint">${r.n_cases} eval cases · ${esc(r.version)}</div></div>
      </div>
      <div class="chips" style="margin-top:.8rem">
        ${r.tools.length ? r.tools.map((t) => `<span class="chip">⚙ ${esc(t)}</span>`).join("") : '<span class="chip">no tools</span>'}
        ${r.gaps.map((g) => `<span class="chip" title="groundability gap - refused">⛔ ${esc(g)}</span>`).join("")}
      </div>
      <div class="hint" style="margin-top:.6rem">${esc(r.id)}</div>
    </a>`;
  $view.innerHTML = `
    <section class="stack">
      <div class="hero">
        <div><div class="kicker">the agent that builds agents</div><h1>Runs</h1>
        <p>Every build in <code>runs/</code>: the committed demos and your scratch builds. Open one to see its evals, the optimizer's decisions and the honest report - or chat with the agent it produced.</p></div>
        <a class="btn btn-pink rw" href="#/build">＋ New build</a>
      </div>
      ${runs.length ? `<div class="grid">${runs.map(card).join("")}</div>` : '<div class="empty">No runs yet. Start one from <a href="#/build">Build</a>.</div>'}
    </section>`;
}

function versionChart(cards) {
  if (!cards.length) return "";
  const grid = [0, 0.25, 0.5, 0.75, 1].map((v) => `<div class="gridline" style="bottom:${v * 100}%"><span>${v * 100}%</span></div>`).join("");
  const cols = cards.map((c) => {
    const kept = c.accepted !== false;
    return `<div class="bar-col"><div class="bar-val">${pct(c.dev_pass_rate)}</div>
      <div class="bar ${kept ? "" : "reverted"}" tabindex="0" data-tip="${esc(
        `<strong>${c.version}</strong> ${c.iteration === 0 ? "baseline" : kept ? "✔ kept" : "✕ reverted"}<br>dev ${pct(c.dev_pass_rate)} · holdout ${pct(c.holdout_pass_rate)} · overall ${pct(c.pass_rate)}`)}"
        style="height:${Math.max(1, c.dev_pass_rate * 100)}%" aria-label="${c.version} dev pass rate ${pct(c.dev_pass_rate)}"></div></div>`;
  }).join("");
  const labels = cards.map((c) => `<div>${c.version}<br><span class="hint">${c.iteration === 0 ? "baseline" : c.accepted === false ? "✕ reverted" : "✔ kept"}</span></div>`).join("");
  return `<div class="chart-wrap"><div class="chart">${grid}${cols}</div><div class="bar-labels">${labels}</div></div>`;
}

function scoreTable(cards) {
  return `<div class="table-wrap"><table><thead><tr><th>version</th><th>decision</th><th class="num">overall</th><th class="num">dev</th><th class="num">holdout</th><th>failures</th></tr></thead><tbody>${
    cards.map((c) => `<tr><td>${c.version}</td><td>${c.iteration === 0 ? "baseline" : c.accepted === false ? "✕ reverted" : "✔ kept"}</td>
      <td class="num">${pct(c.pass_rate)}</td><td class="num">${pct(c.dev_pass_rate)}</td><td class="num">${pct(c.holdout_pass_rate)}</td>
      <td>${Object.entries(c.failures_by_category || {}).map(([k, v]) => `${esc(k)} ${v}`).join(", ") || "none"}</td></tr>`).join("")}</tbody></table></div>`;
}

function overviewPanel(d) {
  const req = d.requirements || {};
  const guard = (req.groundability || []).map((t) => `<tr><td>${esc(t.topic)}</td><td>${t.supported ? "✔ covered" : "⛔ gap → refused"}</td>
    <td class="num">${t.best_dense ?? "–"}</td><td class="num">${t.best_coverage ?? "–"}</td><td>${esc(t.note || "")}</td></tr>`).join("");
  const tools = (d.agent.tool_decisions || []).map((t) => `<tr><td><code>${esc(t.tool)}</code></td><td>${t.attached ? "✔ attached" : "✕ rejected"}</td>
    <td>${esc(t.verdict)}</td><td>${esc(t.quote || "")}</td></tr>`).join("");
  return `<div class="stack">
    <div><h3>Dev pass rate by version</h3><p class="hint">Hatched bars are candidates the optimizer reverted. Hover a bar for holdout and overall.</p>${versionChart(d.scorecards || [])}</div>
    <div><h3>Scorecard</h3>${scoreTable(d.scorecards || [])}</div>
    <div><h3>Groundability guard</h3><p class="hint">Topics the brief asks for, checked against the documents before any agent is built.</p>
      <div class="table-wrap"><table><thead><tr><th>topic</th><th>verdict</th><th class="num">similarity</th><th class="num">term coverage</th><th>note</th></tr></thead><tbody>${guard}</tbody></table></div></div>
    <div><h3>Tool selection</h3><div class="table-wrap"><table><thead><tr><th>tool</th><th>decision</th><th>why</th><th>quoted need</th></tr></thead><tbody>${tools}</tbody></table></div></div>
  </div>`;
}

function optimizerPanel(d) {
  if (!d.changelog?.length) return '<div class="empty">No optimizer iterations - every dev case passed, or the budget stopped it.</div>';
  return `<div class="timeline">${d.changelog.map((e) => `
    <div class="step"><div class="stamp ${e.accepted ? "kept" : "reverted"}">${e.accepted ? "✔ KEPT" : "✕ REVERTED"}</div>
      <div class="card"><div class="row"><h3 style="margin:0">${esc(e.version)} · ${esc(e.category)}</h3><span class="spacer"></span>
        <span class="pill">dev ${pct(e.score_before)} → ${pct(e.score_after)}</span><span class="pill pill-muted">holdout ${pct(e.holdout_before)} → ${pct(e.holdout_after)}</span></div>
        <p><strong>Why:</strong> ${esc(e.rationale)}</p>
        ${e.patch.map((p) => `<pre class="prompt">${esc(p.op)} ${esc(p.path)}\n${esc(typeof p.value === "string" ? p.value : JSON.stringify(p.value))}</pre>`).join("")}
        <p class="hint">Targeted: ${esc(e.targeted_cases.join(", "))} · fixed: ${esc(e.fixed.join(", ") || "none")} · regressed: ${esc(e.regressions.join(", ") || "none")}</p>
      </div></div>`).join("")}</div>`;
}

function casesPanel(d) {
  const types = [...new Set(d.cases.map((c) => c.type))];
  return `<div class="row" style="margin-bottom:1rem" role="group" aria-label="Filter cases">
      <button class="btn btn-small btn-plain" data-f="all">All ${d.cases.length}</button>
      <button class="btn btn-small btn-pink" data-f="fail">Failing ${d.cases.filter((c) => c.passed === false).length}</button>
      ${types.map((t) => `<button class="btn btn-small btn-plain" data-f="${t}">${t}</button>`).join("")}
    </div>
    <div class="table-wrap"><table id="cases"><thead><tr><th>case</th><th>type</th><th>split</th><th>question</th><th>result</th></tr></thead><tbody></tbody></table></div>`;
}

function renderCases(d, filter) {
  const tb = document.querySelector("#cases tbody");
  const rows = d.cases.filter((c) => filter === "all" || (filter === "fail" ? c.passed === false : c.type === filter));
  tb.innerHTML = rows.map((c) => `
    <tr class="clickable" tabindex="0" data-id="${esc(c.id)}"><td><code>${esc(c.id)}</code></td><td>${esc(c.type)}</td><td>${esc(c.split)}</td>
      <td>${esc(c.question)}</td><td>${c.passed === null || c.passed === undefined ? "–" : c.passed ? '<span class="pill pill-good">✔ pass</span>' : `<span class="pill pill-bad">✕ ${esc(c.category || "fail")}</span>`}</td></tr>
    <tr class="detail" data-for="${esc(c.id)}" hidden><td colspan="5">
      <p><strong>Agent answered${c.refused ? " (refused)" : ""}:</strong> ${esc(c.answer || "–")}</p>
      ${c.citations.length ? `<p class="chips">${c.citations.map((x) => `<span class="chip">📄 ${esc(x)}</span>`).join("")}</p>` : ""}
      ${c.should_refuse ? "<p><strong>Expected:</strong> refuse</p>" : `<p><strong>Key facts:</strong> ${esc(c.key_facts.join(" · ") || "–")}<br><strong>Expected sources:</strong> ${esc(c.expected_sources.join(", ") || "–")}${c.expected_tool ? `<br><strong>Expected tool:</strong> ${esc(c.expected_tool)}` : ""}</p>`}
      ${c.judge_notes ? `<p><strong>Grader:</strong> ${esc(c.judge_notes)}</p>` : ""}
    </td></tr>`).join("");
  tb.querySelectorAll("tr.clickable").forEach((tr) => {
    const toggle = () => { const det = tb.querySelector(`tr[data-for="${CSS.escape(tr.dataset.id)}"]`); det.hidden = !det.hidden; };
    tr.addEventListener("click", toggle);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } });
  });
}

function agentPanel(d) {
  const a = d.agent;
  return `<div class="stack">
    <div class="stats">
      <div class="stat"><div class="label">chunking</div><div class="value">${a.chunking?.chunk_size}</div><div class="sub">overlap ${a.chunking?.chunk_overlap}</div></div>
      <div class="stat"><div class="label">retrieval</div><div class="value">top ${a.retrieval?.top_k}</div><div class="sub">bm25 weight ${a.retrieval?.bm25_weight} · rewrite ${a.retrieval?.query_rewrite}</div></div>
      <div class="stat"><div class="label">contract</div><div class="value">${a.output_contract?.max_answer_words}w</div><div class="sub">citations ${a.output_contract?.require_citations ? "required" : "optional"}</div></div>
    </div>
    <div><h3>System prompt</h3><pre class="prompt">${esc(a.system_prompt)}</pre></div>
    <div><h3>Refusal message</h3><p>${esc(a.output_contract?.refusal_message)}</p></div>
  </div>`;
}

async function viewRun(id, tab = "overview") {
  setTab("runs");
  const d = await api(`/api/run?id=${enc(id)}`);
  const s = d.summary;
  const cards = d.scorecards || [];
  const kept = (d.changelog || []).filter((e) => e.accepted).length;
  const counts = d.cases.reduce((m, c) => ((m[c.type] = (m[c.type] || 0) + 1), m), {});
  const cal = d.calibration || {};
  const tabs = [["overview", "Overview"], ["optimizer", "Optimizer"], ["cases", "Cases"], ["agent", "Agent"], ["report", "Report"]];
  if (d.regressions.length) tabs.push(["regression", `Regression (${d.regressions.length})`]);
  $view.innerHTML = `
    <section class="stack">
      <a href="#/runs" class="hint">← all runs</a>
      <div class="hero"><div><div class="kicker">${esc(s.id)}</div><h1>${esc(s.name)}</h1><p>${esc(s.description)}</p></div>
        <div class="row"><a class="btn btn-blue" href="#/chat/${enc(id)}">💬 Chat with agent</a>
        <button class="btn btn-green rw" id="regress" ${s.finished ? "" : "disabled"} title="Re-run the saved eval set against this agent and diff every case">↻ Regression check</button>
        <label class="btn btn-orange rw ${s.finished ? "" : "disabled"}" id="regress-docs-label" tabindex="0" role="button" title="Upload the changed documents: the agent is regenerated from them, the old evals re-run, and cases whose expected facts changed are flagged">📄 Documents changed…<input id="regress-docs" type="file" multiple accept=".pdf,.docx,.md,.txt,.csv" hidden ${s.finished ? "" : "disabled"}></label></div></div>
      <div class="stats">
        <div class="stat bg-yellow"><div class="label">holdout (headline)</div><div class="value">${s.holdout_total ? `${s.holdout_passed}/${s.holdout_total}` : "–"}</div><div class="sub">never seen by the optimizer</div></div>
        <div class="stat"><div class="label">overall</div><div class="value">${pct(s.baseline)} → ${pct(s.final)}</div><div class="sub">baseline → final ${esc(s.version)}</div></div>
        <div class="stat"><div class="label">optimizer</div><div class="value">${kept}/${(d.changelog || []).length}</div><div class="sub">changes kept</div></div>
        <div class="stat"><div class="label">judge calibration</div><div class="value">${pct(cal.overall_accuracy)}</div><div class="sub">${cal.n_cases ?? 0} cases, gold vs corrupted</div></div>
        <div class="stat"><div class="label">eval cases</div><div class="value">${d.cases.length}</div><div class="sub">${Object.entries(counts).map(([k, v]) => `${k} ${v}`).join(" · ")}</div></div>
      </div>
      <div><div class="subtabs" role="tablist">${tabs.map(([k, v]) => `<button role="tab" data-t="${k}" aria-selected="${k === tab}">${v}</button>`).join("")}</div>
      <div class="panel" id="panel" role="tabpanel"></div></div>
    </section>`;

  const panel = document.getElementById("panel");
  const show = async (t) => {
    document.querySelectorAll(".subtabs button").forEach((b) => b.setAttribute("aria-selected", b.dataset.t === t));
    if (t === "overview") panel.innerHTML = overviewPanel(d);
    if (t === "optimizer") panel.innerHTML = optimizerPanel(d);
    if (t === "agent") panel.innerHTML = agentPanel(d);
    if (t === "report") panel.innerHTML = `<div class="md">${d.report ? md(d.report) : '<div class="empty">No report yet - the build has not finished.</div>'}</div>`;
    if (t === "regression") {
      const names = [...d.regressions].reverse();
      const load = async (name) => {
        const r = await api(`/api/regression?id=${enc(id)}&name=${enc(name)}`);
        document.getElementById("regmd").innerHTML = md(r.markdown);
      };
      panel.innerHTML = `<div class="row" style="margin-bottom:1rem"><label for="regpick"><strong>Report</strong></label>
          <select id="regpick" style="max-width:22rem">${names.map((n, i) => `<option value="${esc(n)}">${esc(n)}${i === 0 ? " (latest)" : ""}</option>`).join("")}</select></div>
        <div class="md" id="regmd"></div>`;
      document.getElementById("regpick").addEventListener("change", (e) => load(e.target.value));
      await load(names[0]);
    }
    if (t === "cases") {
      panel.innerHTML = casesPanel(d);
      renderCases(d, "all");
      panel.querySelectorAll("[data-f]").forEach((b) => b.addEventListener("click", () => renderCases(d, b.dataset.f)));
    }
    panel.querySelectorAll("[data-tip]").forEach((el) => tipOn(el, el.dataset.tip));
  };
  document.querySelectorAll(".subtabs button").forEach((b) => b.addEventListener("click", () => show(b.dataset.t)));
  const startRegress = async (files) => {
    const fd = new FormData();
    fd.append("run", id);
    for (const f of files || []) fd.append("files", f);
    try { const j = await api("/api/regress", { method: "POST", body: fd }); location.hash = `#/job/${j.id}`; }
    catch (e) { toast(e.message); }
  };
  document.getElementById("regress").addEventListener("click", () => startRegress());
  document.getElementById("regress-docs").addEventListener("change", (e) => { if (e.target.files.length) startRegress(e.target.files); });
  document.getElementById("regress-docs-label").addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); document.getElementById("regress-docs").click(); }
  });
  show(tab);
}

// ------------------------------------------------------------------ chat
async function viewChat(runId) {
  setTab("chat");
  const runs = (await api("/api/runs")).filter((r) => r.finished);
  const current = runId || runs[0]?.id;
  $view.innerHTML = `
    <section class="stack">
      <div class="hero"><div><div class="kicker">generic chat runner</div><h1>Chat</h1><p>Talk to any agent ForgeAI produced. Answers come only from that agent's documents; citations, tool calls and refusals are shown as they happened.</p></div></div>
      <div class="card"><div class="row"><label class="field" for="run" style="margin:0">Agent</label>
        <select id="run" style="max-width:420px">${runs.map((r) => `<option value="${esc(r.id)}" ${r.id === current ? "selected" : ""}>${esc(r.name)} — ${esc(r.id)}</option>`).join("")}</select></div></div>
      <div class="card"><div class="chat-log" id="log" aria-live="polite"><div class="empty">Ask something the documents cover - or something they don't, and watch it refuse.</div></div>
        <form id="ask" class="row" style="margin-top:1rem"><label class="sr-only" for="q">Question</label>
          <input id="q" type="text" placeholder="Ask this agent a question…" autocomplete="off" style="flex:1;min-width:220px">
          <button class="btn btn-pink" type="submit">Send ➜</button></form></div>
    </section>`;
  const $log = document.getElementById("log");
  document.getElementById("run").addEventListener("change", (e) => { location.hash = `#/chat/${enc(e.target.value)}`; });
  document.getElementById("ask").addEventListener("submit", async (e) => {
    e.preventDefault();
    const $q = document.getElementById("q"); const q = $q.value.trim(); if (!q) return;
    if ($log.querySelector(".empty")) $log.innerHTML = "";
    $log.insertAdjacentHTML("beforeend", `<div class="msg user">${esc(q)}</div><div class="msg agent" id="pending">thinking…</div>`);
    $q.value = ""; $log.scrollTop = $log.scrollHeight;
    const btn = e.target.querySelector("button"); btn.disabled = true;
    try {
      const t = await api("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ run: document.getElementById("run").value, question: q }) });
      const r = t.response;
      document.getElementById("pending").outerHTML = `<div class="msg agent ${r.refused ? "refused" : ""}">
        ${r.refused ? '<span class="pill">⛔ refused</span> ' : ""}${esc(r.answer)}
        <div class="meta">${r.citations.map((c) => `<span class="chip">📄 ${esc(c.doc_id)}</span>`).join("")}
          ${t.tool_calls.map((c) => `<span class="chip">⚙ ${esc(c.tool)}(${esc(JSON.stringify(c.args))})</span>`).join("")}
          <span class="chip">${t.latency_s}s</span></div>
        ${t.contract_violations.length ? `<p class="hint">contract: ${esc(t.contract_violations.join("; "))}</p>` : ""}
        <details><summary>retrieved passages (${t.retrieved.length})</summary>${t.retrieved.map((x) => `<div class="mono">${esc(x.chunk_id)} · ${x.score}</div>`).join("")}</details>
      </div>`;
    } catch (err) {
      document.getElementById("pending").outerHTML = `<div class="msg agent refused">Error: ${esc(err.message)}</div>`;
    }
    btn.disabled = false; $log.scrollTop = $log.scrollHeight;
  });
}

// ------------------------------------------------------------------ build + jobs
async function viewBuild() {
  setTab("build");
  const jobs = await api("/api/jobs");
  const active = jobs.find((j) => j.status === "running");
  $view.innerHTML = `
    <section class="stack">
      <div class="hero"><div><div class="kicker">brief + documents → tested agent</div><h1>New build</h1>
        <p>Runs unattended (<code>--auto</code>): clarifying questions are answered with conservative defaults and logged as assumptions. Takes about 10-15 minutes on a T4 GPU.</p></div></div>
      ${active ? `<div class="card bg-orange"><strong>${esc(active.label)}</strong> is running. <a href="#/job/${active.id}">Watch it →</a></div>` : ""}
      <form id="build" class="card stack">
        <div><label class="field" for="name">Build name</label><input id="name" name="name" type="text" required pattern="[A-Za-z0-9][A-Za-z0-9_\\-]{0,48}" placeholder="it-helpdesk"></div>
        <div><label class="field" for="brief">Brief</label><textarea id="brief" name="brief" required placeholder="Build an assistant that answers … for … It should … and never …"></textarea></div>
        <div><span class="field">Documents</span>
          <label class="drop" id="drop" for="files">Drop PDF, DOCX, MD, TXT or CSV files here, or click to choose<input id="files" name="files" type="file" multiple accept=".pdf,.docx,.md,.txt,.csv" hidden></label>
          <div class="chips" id="picked" style="margin-top:.6rem"></div></div>
        <div style="max-width:260px"><label class="field" for="mm">Budget (minutes, optional)</label><input id="mm" name="max_minutes" type="number" min="1" step="1" placeholder="no cap"></div>
        <div><button class="btn btn-pink" type="submit" ${active ? "disabled" : ""}>⚒ Forge it</button></div>
      </form>
      ${jobs.length ? `<div class="card"><h3>Jobs this session</h3><ul>${jobs.map((j) => `<li><a href="#/job/${j.id}">${esc(j.label)}</a> - ${esc(j.status)} (${j.elapsed}s)</li>`).join("")}</ul></div>` : ""}
    </section>`;
  const $files = document.getElementById("files"); const $drop = document.getElementById("drop");
  let files = [];
  const showPicked = () => { document.getElementById("picked").innerHTML = files.map((f) => `<span class="chip">📄 ${esc(f.name)}</span>`).join(""); };
  $files.addEventListener("change", () => { files = [...$files.files]; showPicked(); });
  ["dragenter", "dragover"].forEach((ev) => $drop.addEventListener(ev, (e) => { e.preventDefault(); $drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => $drop.addEventListener(ev, (e) => { e.preventDefault(); $drop.classList.remove("over"); }));
  $drop.addEventListener("drop", (e) => { files = [...e.dataTransfer.files]; showPicked(); });
  document.getElementById("build").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!files.length) { toast("Add at least one document."); return; }
    const fd = new FormData();
    fd.append("name", document.getElementById("name").value.trim());
    fd.append("brief", document.getElementById("brief").value);
    const mm = document.getElementById("mm").value; if (mm) fd.append("max_minutes", mm);
    files.forEach((f) => fd.append("files", f));
    try { const j = await api("/api/build", { method: "POST", body: fd }); location.hash = `#/job/${j.id}`; }
    catch (err) { toast(err.message); }
  });
}

async function viewJob(id) {
  setTab("build");
  $view.innerHTML = `
    <section class="stack">
      <a href="#/build" class="hint">← build</a>
      <div class="hero"><div><div class="kicker" id="jkind">job</div><h1 id="jlabel">…</h1></div><span class="pill" id="jstatus">…</span></div>
      <div class="console" id="console" aria-live="polite"></div>
      <div id="jdone"></div>
    </section>`;
  const $c = document.getElementById("console");
  let since = 0;
  const cls = (l) => (/\bGAP\b/.test(l) ? "gap" : /ERROR|Traceback|FAILED/.test(l) ? "err" : /PASS|accepted|done:/.test(l) ? "ok" : "");
  const tick = async () => {
    let j;
    try { j = await api(`/api/job?id=${enc(id)}&since=${since}`); } catch (e) { toast(e.message); return; }
    document.getElementById("jkind").textContent = j.kind;
    document.getElementById("jlabel").textContent = j.label;
    const st = document.getElementById("jstatus");
    st.textContent = `${j.status} · ${j.elapsed}s`;
    st.className = `pill ${j.status === "done" ? "pill-good" : j.status === "failed" ? "pill-bad" : "pill-warn"}`;
    const atBottom = $c.scrollTop + $c.clientHeight >= $c.scrollHeight - 30;
    j.lines.forEach((l) => { const div = document.createElement("div"); div.className = cls(l); div.textContent = l; $c.appendChild(div); });
    since = j.next;
    if (atBottom) $c.scrollTop = $c.scrollHeight;
    if (j.status === "running") { pollTimer = setTimeout(tick, 1500); return; }
    if (j.result?.run) {
      const tab = j.kind === "regress" ? "regression" : "overview";
      document.getElementById("jdone").innerHTML = `<a class="btn btn-green" href="#/run/${enc(j.result.run)}/${tab}">Open ${j.kind === "regress" ? "regression report" : "run"} →</a>`;
    }
  };
  tick();
}

// ------------------------------------------------------------------ router
async function route() {
  clearTimeout(pollTimer); $tip.hidden = true;
  const parts = location.hash.replace(/^#\/?/, "").split("/");
  const [page, a, b] = parts;
  try {
    if (page === "run" && a) await viewRun(decodeURIComponent(a), b || "overview");
    else if (page === "chat") await viewChat(a ? decodeURIComponent(a) : null);
    else if (page === "build") await viewBuild();
    else if (page === "job" && a) await viewJob(a);
    else await viewRuns();
  } catch (e) {
    $view.innerHTML = `<div class="empty">Something went wrong: ${esc(e.message)}</div>`;
  }
  $view.focus({ preventScroll: true });
}

theme();
window.addEventListener("hashchange", route);
health(); setInterval(health, 30000);
route();
