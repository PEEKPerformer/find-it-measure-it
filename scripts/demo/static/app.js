/* Find It, Measure It: demo front end. Plain JS, no external requests: every number shown comes
   from the local server (live fimi calls or pipeline output files). */
"use strict";

const S = {
  fields: [], examples: [], nMarkers: 10,
  field: null, meta: {}, channel: "se", note: null,
  plan: null, params: null, afmMode: "use", reveal: false,
  selected: null, card: null, busy: false, showJson: false, hlAction: null,
};
const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";
const BLUE = "#257de0", BLUE_D = "#0f4a96", INK = "#191919";

// ------------------------------------------------------------------ formatting
const MINUS = "−";
function num(v, d) {
  if (v === null || v === undefined || !isFinite(v)) return "n/a";
  const s = Number(v).toFixed(d);
  return s.replace("-", MINUS);
}
function dec(v, unit) {
  const a = Math.abs(v);
  if (unit === "nm") return a >= 20 ? 0 : 1;
  if (unit === "%") return a >= 10 ? 1 : 2;
  if (unit === "um") return a >= 10 ? 1 : 2;
  if (a === 0) return 2;
  return a >= 100 ? 0 : a >= 10 ? 1 : a >= 1 ? 2 : 3;
}
function pm(v, s, unit) {
  if (v === null || v === undefined || !isFinite(v)) return "n/a";
  const d = dec(v, unit);
  const u = unit ? " " + unit.replace("um2", "µm²").replace("um", "µm") : "";
  if (s === null || s === undefined || !isFinite(s)) return num(v, d) + u;
  return num(v, d) + " ± " + num(s, Math.max(d, s < 1 ? 1 : 0)) + u;
}
function txt(s) {  // pipeline text: show units and +- the way the rest of the page does
  return String(s).replace(/\+\/-|\+-/g, "±").replace(/\bum\b/g, "µm").replace(/ -(?=\d)/g, " " + MINUS)
    .replace(/ -> /g, " → ").replace(/>=/g, "≥").replace(/<=/g, "≤");
}
function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined) e.append(c instanceof Node ? c : document.createTextNode(c));
  return e;
}
function sv(tag, attrs, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v !== null && v !== undefined) e.setAttribute(k, v);
  for (const c of kids.flat()) if (c) e.append(c instanceof Node ? c : document.createTextNode(c));
  return e;
}
async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

// ------------------------------------------------------------------ start
async function init() {
  const f = await api("/api/fields");
  S.fields = f.fields; S.examples = f.examples; S.nMarkers = f.n_markers;
  const nav = $("fields");
  for (const fd of S.fields) {
    nav.append(el("button", { type: "button", "data-key": fd.key, "aria-pressed": "false", onclick: () => switchField(fd.key) }, fd.label));
  }
  const chips = $("chips");
  for (const ex of S.examples) {
    chips.append(el("button", { type: "button", class: "chip" + (ex.id === "refuse" ? " refuse" : ""), "data-ex": ex.id,
      title: ex.text, onclick: () => useExample(ex) }, ex.label));
  }
  const sp = S.examples[0];
  $("req").value = sp.text;
  $("budget").value = sp.budget_min ? String(sp.budget_min) : "";
  $("askform").addEventListener("submit", (e) => { e.preventDefault(); submit(); });
  window.addEventListener("resize", () => drawOverlays());
  await loadField(sp.field || "brass_main");
}

function useExample(ex) {
  $("req").value = ex.text;
  $("budget").value = ex.budget_min ? String(ex.budget_min) : "";
  submit(ex.field);
}

async function switchField(key) {
  if (key === S.field) return;
  S.selected = null; S.card = null;
  await loadField(key);
  renderCard();
  if (S.plan && S.plan.field !== key) { renderPlan(); drawOverlays(); }
}

async function loadField(key) {
  if (!S.meta[key]) S.meta[key] = await api("/api/field?key=" + encodeURIComponent(key));
  S.field = key;
  const m = S.meta[key];
  for (const b of document.querySelectorAll("#fields button")) b.setAttribute("aria-pressed", String(b.dataset.key === key));
  const ch = m.channels.find((c) => c.id === S.channel && c.available);
  if (!ch) S.channel = "se";
  S.note = null;
  $("view").setAttribute("viewBox", `0 0 ${m.grid.nx} ${m.grid.ny}`);
  for (const id of ["bg", "under", "chimg"]) { $(id).setAttribute("width", m.grid.nx); $(id).setAttribute("height", m.grid.ny); }
  $("under").setAttribute("href", `/assets/${key}/ch_se.png`);
  renderTabs(); renderChannel(); renderGauge();
  if (!S.plan || S.plan.field !== key) renderPlan();
  drawOverlays();
}

// ------------------------------------------------------------------ channels
function renderTabs() {
  const m = S.meta[S.field], tabs = $("tabs");
  tabs.replaceChildren();
  for (const c of m.channels) {
    const b = el("button", { type: "button", role: "tab", class: "tab" + (c.available ? "" : " off"), "data-ch": c.id,
      "aria-selected": String(c.available && c.id === S.channel), "aria-disabled": String(!c.available),
      title: c.available ? c.note : "Not available: " + c.reason,
      onclick: () => { if (c.available) { S.channel = c.id; S.note = null; } else { S.note = c; } renderTabs(); renderChannel(); drawOverlays(); } }, c.label);
    tabs.append(b);
  }
}

function renderChannel() {
  const m = S.meta[S.field];
  const c = m.channels.find((x) => x.id === S.channel);
  $("chimg").setAttribute("href", `/assets/${S.field}/${c.png}`);
  $("under").setAttribute("display", c.id === "se" ? "none" : "inline");
  const cap = $("caption");
  cap.replaceChildren();
  if (c.kind === "cat") {
    cap.append(el("span", { class: "legend" }, c.legend.map((l) => el("span", {}, el("i", { style: `background:${l.color}` }), l.name))));
  } else if (c.range) {
    const grad = { gray: "linear-gradient(90deg,#000,#fff)",
      viridis: "linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725)",
      magma: "linear-gradient(90deg,#000004,#51127c,#b73779,#fc8961,#fcfdbf)" }[c.cmap];
    const u = c.unit === "nm" ? " nm" : c.unit === "% contrast" ? " %" : "";
    const du = c.unit === "nm" ? "nm" : c.unit === "% contrast" ? "%" : "";
    cap.append(el("span", { class: "cbar" }, num(c.range[0], dec(c.range[0], du)) + u,
      el("span", { class: "ramp", style: `background:${grad}` }), num(c.range[1], dec(c.range[1], du)) + u,
      el("span", { class: "muted" }, (u ? "" : `${c.unit}; `) + (c.kind === "height" ? "field median 0; 1st-99th percentile" : "1st-99th percentile"))));
  }
  cap.append(el("span", {}, c.note + (c.coverage < 0.98 ? `; covers ${num(100 * c.coverage, 0)} % of the field` : "")));
  const nb = $("notice");
  nb.hidden = !S.note;
  nb.replaceChildren();
  if (S.note) nb.append(el("button", { type: "button", class: "x", title: "Close", onclick: () => { S.note = null; renderChannel(); drawOverlays(); } }, "×"),
    el("strong", {}, `${S.note.label}: not available on ${S.meta[S.field].label.toLowerCase()}. `), S.note.reason);
}

// ------------------------------------------------------------------ request and plan
function currentParams() {
  const b = $("budget").value;
  return { text: $("req").value.trim(), field: S.field, budget_min: b ? Number(b) : null, afm_mode: S.afmMode };
}

async function submit(preferField) {
  if (S.busy) return;
  const p = currentParams();
  if (!p.text) return;
  if (preferField && preferField !== S.field) await loadField(preferField);
  p.field = S.field;
  if (S.afmMode === "hidden" && !(S.fields.find((f) => f.key === S.field) || {}).reveal_available) { S.afmMode = "use"; p.afm_mode = "use"; }
  setBusy(true, "Parsing and planning");
  try {
    const r = await api("/api/plan", p);
    S.params = p;
    if (r.clarification) {
      S.plan = null; S.selected = null; S.card = null;
      renderParsed(r); renderPlan(); drawOverlays(); renderCard();
      return;
    }
    if (r.error) { renderParsed(r); alertPlan(r.error); return; }
    if (r.field !== S.field) await loadField(r.field);
    S.plan = r;
    if (S.selected && !planHas(S.selected)) { S.selected = null; S.card = null; }
    renderParsed(r); renderPlan(); drawOverlays();
    if (S.selected) await openCard(S.selected, true); else renderCard();
  } catch (e) {
    alertPlan(String(e.message || e));
  } finally { setBusy(false); }
}

function planHas(fid) { return S.plan && (S.plan.ranked.concat(S.plan.served_extra)).some((r) => r.id === fid); }

function setBusy(on, label) {
  S.busy = on;
  $("go").disabled = on; $("go").textContent = on ? "Planning…" : "Plan";
  $("veil").hidden = !on; if (label) $("veiltext").textContent = label;
}

function alertPlan(msg) {
  $("plancard").replaceChildren(el("h2", {}, "Plan"), el("div", { class: "clar" }, el("span", { class: "q" }, "Not planned:"), msg));
}

function renderParsed(r) {
  const box = $("parsed");
  box.replaceChildren();
  const pr = r.parsed;
  if (r.clarification) {
    box.append(el("div", { class: "clar" }, el("span", { class: "q" }, "The parser asks:"),
      el("span", {}, r.clarification.question), el("span", { class: "muted small" }, `(${r.clarification.reason.replace(/_/g, " ")})`)));
  } else {
    box.append(el("span", { class: "lead" }, "Parsed:"));
    for (const it of pr.items) box.append(el("span", { class: "pill" }, el("b", {}, it.label), txt(it.value)));
  }
  box.append(el("button", { type: "button", class: "linkbtn", onclick: () => { S.showJson = !S.showJson; $("specjson").hidden = !S.showJson; } }, "JSON"));
  const t = r.timing_ms || {};
  const parts = [`parse ${num(t.parse, 1)} ms`];
  if (t.find !== undefined) parts.push(`rank ${num(t.find, 0)} ms`, `plan ${num(t.recommend, 0)} ms`);
  box.append(el("span", { class: "timing" }, parts.join(" · ") + (r.cached ? " (cached)" : "")));
  $("specjson").textContent = JSON.stringify(pr.spec_json, null, 1);
  $("specjson").hidden = !S.showJson;
}

// ------------------------------------------------------------------ plan panel
function setMode(mode) {
  if (S.afmMode === mode) return;
  S.afmMode = mode; S.reveal = false;
  if (S.plan) submit(); else renderPlan();
}

function renderPlan() {
  const pc = $("plancard"), lc = $("listcard");
  const P = S.plan && S.plan.field === S.field ? S.plan : null;
  const fmeta = S.fields.find((f) => f.key === S.field) || {};
  const m = S.meta[S.field];
  pc.replaceChildren();
  // mode control (always visible, so the retrospective test is one click away)
  const seg = el("span", { class: "seg" },
    el("button", { type: "button", "aria-pressed": String(S.afmMode === "use"), onclick: () => setMode("use") }, "uses existing AFM"),
    el("button", { type: "button", "aria-pressed": String(S.afmMode === "hidden"), disabled: !fmeta.reveal_available,
      title: fmeta.reveal_available ? "Hide every AFM-derived value from the ranking and the plan" : fmeta.reveal_reason,
      onclick: () => setMode("hidden") }, "AFM hidden (retrospective test)"));
  const rv = el("button", { type: "button", class: "switch", "aria-pressed": String(S.reveal),
    disabled: !(P && S.afmMode === "hidden"), onclick: () => { S.reveal = !S.reveal; renderPlan(); } },
    S.reveal ? "AFM revealed" : "Reveal AFM");
  pc.append(el("h2", {}, "Plan"), el("div", { class: "mode" }, el("span", { class: "muted" }, "Planner"), seg, rv));
  if (!fmeta.reveal_available) pc.append(el("div", { class: "how" }, fmeta.reveal_reason));
  if (S.afmMode === "hidden") {
    pc.append(el("div", { class: "retrolabel" }, el("strong", {}, "Retrospective test. "),
      S.reveal ? "The plan below was made with the AFM hidden; the AFM column now shows what the AFM measured at the ranked features."
               : "Every AFM-derived value is hidden from the ranking and the plan. Reveal AFM to compare the BSD predictions with the AFM."));
  }
  if (!P) {
    lc.hidden = true;
    pc.append(el("p", { class: "muted" }, S.plan ? `The last plan is on ${S.plan.field_label}. Submit the request again to plan on this field.`
      : `${m.n_features} features in the table for ${m.label}: ` +
        Object.entries(m.verdict_counts).map(([k, v]) => `${v} ${k}`).join(", ") + ". Submit a request to rank them and plan measurements."));
    return;
  }
  const R = P.readout;
  const frac = Math.min(1, R.used_min / R.budget_min);
  pc.append(el("div", { class: "how" }, `${P.field_label}: ${P.resolved_how}.`));
  pc.append(el("div", { class: "readout" },
    el("div", { class: "stat" }, el("div", { class: "big" }, num(R.used_min, 1), el("small", {}, ` / ${num(R.budget_min, 0)} min`)),
      el("div", { class: "meter" }, el("div", { style: `width:${(100 * frac).toFixed(1)}%` })),
      el("div", { class: "lab" }, `time used; budget ${P.budget.source}`)),
    el("div", { class: "stat" }, el("div", { class: "big" }, num(R.bits, 1), el("small", {}, " bits")),
      el("div", { class: "lab" }, `expected information, ${R.n_actions} action${R.n_actions === 1 ? "" : "s"} from ${R.candidates} candidates`)),
    el("div", { class: "stat" }, el("div", { class: "big" }, String(R.covered_by_afm), el("small", {}, ` of ${R.top_n}`)),
      el("div", { class: "lab" }, "top matches already inside the existing AFM scan"))));
  if (S.afmMode === "hidden" && S.reveal && P.reveal) pc.append(revealBlock(P));
  // actions
  const ul = el("ul", { class: "actions" });
  if (!P.actions.length) ul.append(el("li", {}, el("span"), el("span", { class: "muted" }, "No action adds information within the budget (see notes).")));
  for (const a of P.actions) {
    const li = el("li", { "data-n": a.n, class: S.hlAction === a.n ? "hl" : "",
      onmouseenter: () => highlightAction(a.n), onmouseleave: () => highlightAction(null),
      onclick: (e) => e.currentTarget.classList.toggle("open") },
      el("span", { class: "badge" }, `#${a.n}`), el("span", {}, txt(a.label), el("span", { class: "muted small" }, ` · ${a.features.length} feature${a.features.length === 1 ? "" : "s"}`)),
      el("span", { class: "t" }, `${num(a.time_min, 1)} min`),
      el("div", { class: "why" }, txt(a.why)));
    ul.append(li);
  }
  pc.append(el("h3", {}, "Recommended measurements (click for why)"), ul);
  if (P.notes.length) {
    pc.append(el("details", { class: "notes" }, el("summary", {}, `Planner notes (${P.notes.length})`),
      el("ul", {}, P.notes.map((n) => el("li", {}, txt(n))))));
  }
  renderList(P);
}

function revealBlock(P) {
  const wrap = el("div", { class: "retrolabel" });
  const q = P.goal_quantity || P.quantities[0];
  const pq = q ? P.reveal.per_quantity[q] : null;
  if (pq) {
    wrap.append(el("div", {}, `${qname(q)}: ${pq.n_with_afm} of the ${pq.n_ranked} ranked features lie where the AFM measured. ` +
      (pq.spearman !== undefined && pq.spearman !== null ? `Rank agreement BSD vs AFM over them: Spearman ${num(pq.spearman, 2)} (small n, illustration).`
        : "Too few to compute a rank correlation.")));
  }
  const rows = (S.meta[P.field].retrospective || []);
  if (rows.length) {
    const t = el("table", { class: "ranked", style: "margin-top:6px" },
      el("tr", {}, el("th", {}, "Sealed test"), el("th", {}, "ρ BSD"), el("th", {}, "ρ SE texture"),
        el("th", {}, "AFM min to find 3"), el("th", {}, "random")),
      rows.map((r) => el("tr", {}, el("td", {}, r.query.replace(/_/g, " ")), el("td", { class: "v" }, num(r.rho_bsd, 2)),
        el("td", { class: "v" }, num(r.rho_se, 2)), el("td", { class: "v" }, num(r.t_planner, 1)), el("td", { class: "v" }, num(r.t_random, 1)))));
    wrap.append(t, el("div", { class: "small muted", style: "margin-top:4px" },
      "ρ: rank correlation with the AFM over the tiles. " + txt(P.reveal.caveat) + " " + txt(S.meta[P.field].retrospective_source) + "."));
  }
  return wrap;
}

function qname(q) {
  return { roughness: "Sq (1 µm)", relief: "relief", height: "height", depth: "depth", zn_fraction: "Zn fraction",
    stiffness_ratio: "stiffness ratio", size: "size" }[q] || q;
}

function renderList(P) {
  const lc = $("listcard");
  lc.hidden = false;
  lc.replaceChildren();
  const q = P.goal_quantity || P.quantities[0] || null;
  const showAfm = S.afmMode === "hidden" && S.reveal;
  const head = el("tr", {}, el("th", {}, "#"), el("th", {}, "feature"), el("th", {}, "P(match)"),
    q ? el("th", {}, S.afmMode === "hidden" ? "predicted, no AFM" : "best estimate") : null,
    showAfm && q ? el("th", {}, "AFM measured") : null,
    showAfm ? null : el("th", {}, "in AFM"), el("th", {}, "box"));
  const tb = el("table", { class: "ranked" }, head);
  for (const r of P.ranked) {
    const v = q ? r.values[q] : null;
    let est = null;
    if (v) {
      est = v.best !== null ? el("span", {}, pm(v.best, v.best_sigma, v.unit), el("span", { class: "src" }, v.best_src))
        : el("span", { class: "no" }, S.afmMode === "hidden" ? "no prediction" : "no estimate");
    }
    const tr = el("tr", { class: "row" + (S.selected === r.id ? " sel" : ""), "data-id": r.id, onclick: () => openCard(r.id) },
      el("td", {}, el("span", { class: "rk" + (r.served_by.length ? " served" : "") }, String(r.rank))),
      el("td", {}, el("div", {}, r.kind.replace(/_/g, " ")), el("div", { class: "fid" }, r.id)),
      el("td", { class: "v" }, num(r.p_match, 2)),
      q ? el("td", { class: "v" }, est) : null,
      showAfm && q ? el("td", { class: "v afmv" }, v && v.afm !== null ? pm(v.afm, v.afm_sigma, v.unit) : el("span", { class: "no" }, "outside AFM")) : null,
      showAfm ? null : el("td", { class: r.in_afm ? "yes" : "no" }, r.in_afm ? "yes" : "no"),
      el("td", { class: "v" }, r.served_by.length ? r.served_by.map((n) => `#${n}`).join(" ") : el("span", { class: "no" }, "–")));
    tb.append(tr);
  }
  lc.append(...[el("h2", {}, `Top ${P.ranked.length} matches`),
    q ? el("div", { class: "how" }, `Value shown: ${qname(q)} ± 1σ, the planner's best estimate` +
      (S.afmMode === "hidden" ? " with every AFM value hidden" : "") + "; the small tag names the instrument it came from.") : null,
    tb].filter(Boolean));
  const crit = P.criteria.map((c) => {
    const th = c.threshold && c.threshold.value ? ` (threshold ${c.threshold.value.filter((x) => x !== null).map((x) => num(x, dec(x, c.threshold.unit))).join(", ")} ${c.threshold.unit || ""})` : "";
    return el("li", {}, txt(c.desc + th), el("span", { class: "muted" }, ` – evidence: ${c.source}`));
  });
  if (crit.length) lc.append(el("details", { class: "notes" }, el("summary", {}, "How P(match) is computed"),
    el("p", {}, "P(match) is the product of the per-criterion probabilities. Values are the best estimate: AFM where it measured the feature, otherwise BSD, with 1σ."),
    el("ul", {}, crit)));
  if (P.served_extra.length) lc.append(el("div", { class: "small muted", style: "margin-top:6px" },
    `Small blue dots: ${P.served_extra.length} lower-ranked feature${P.served_extra.length === 1 ? "" : "s"} also inside a recommended box.`));
}

function highlightAction(n) {
  S.hlAction = n;
  for (const li of document.querySelectorAll(".actions li")) li.classList.toggle("hl", Number(li.dataset.n) === n);
  for (const g of document.querySelectorAll("#g-actions .act")) g.classList.toggle("hl", Number(g.dataset.n) === n);
}

// ------------------------------------------------------------------ overlays
function scaleK() {
  const svg = $("view"), m = S.meta[S.field];
  const r = svg.getBoundingClientRect();
  if (!r.width || !r.height) return 1;
  return Math.max(m.grid.nx / r.width, m.grid.ny / r.height);   // viewBox units per screen pixel
}

function drawOverlays() {
  const m = S.meta[S.field];
  if (!m) return;
  const k = scaleK();
  const gA = $("g-afm"), gB = $("g-actions"), gM = $("g-markers"), gS = $("g-scale");
  gA.replaceChildren(); gB.replaceChildren(); gM.replaceChildren(); gS.replaceChildren();
  // existing AFM footprint (dashed, white over a dark halo), from the measured registration
  if (m.afm_outline_px) {
    const pts = m.afm_outline_px.map((p) => p.join(",")).join(" ");
    gA.append(sv("polyline", { points: pts, class: "afmline", stroke: "#000", "stroke-width": 4 * k, "stroke-opacity": 0.55, fill: "none" }),
      sv("polyline", { points: pts, class: "afmline", stroke: "#fff", "stroke-width": 2 * k, "stroke-dasharray": `${7 * k} ${5 * k}`, fill: "none" }));
    const p0 = m.afm_outline_px.reduce((a, b) => (a[1] + a[0] * 0.001 < b[1] + b[0] * 0.001 ? a : b));
    const lx = Math.min(Math.max(p0[0] + 6 * k, 4 * k), m.grid.nx - 150 * k), ly = Math.max(p0[1] - 7 * k, 14 * k);
    gA.append(sv("text", { x: lx, y: ly, "font-size": 13 * k, class: "lbl", fill: "#191919", stroke: "#fff", "stroke-width": 3.5 * k, style: "fill:#191919" }, "existing AFM scan"));
  }
  drawScale(gS, m, k);
  const P = S.plan && S.plan.field === S.field ? S.plan : null;
  if (!P) return;
  // recommended actions (blue)
  const labelAll = P.actions.length <= 6;
  for (const a of P.actions) {
    const g = sv("g", { class: "act" + (S.hlAction === a.n ? " hl" : ""), "data-n": a.n });
    g.addEventListener("mouseenter", () => highlightAction(a.n));
    g.addEventListener("mouseleave", () => highlightAction(null));
    const x = a.u - a.w_px / 2, y = a.v - a.h_px / 2;
    const sw = 2.6 * k;
    if (a.kind === "eds_point") {
      const r = Math.max(a.pad_px, 6 * k), c = 7 * k;
      g.append(sv("circle", { cx: a.u, cy: a.v, r, class: "halo", "stroke-width": sw + 3 * k }),
        sv("circle", { cx: a.u, cy: a.v, r, fill: "none", stroke: BLUE, "stroke-width": sw, "stroke-dasharray": `${4 * k} ${3 * k}`, class: "stroke" }),
        sv("path", { d: `M${a.u - c},${a.v}H${a.u + c}M${a.u},${a.v - c}V${a.v + c}`, stroke: "#fff", "stroke-width": sw + 3 * k }),
        sv("path", { d: `M${a.u - c},${a.v}H${a.u + c}M${a.u},${a.v - c}V${a.v + c}`, stroke: BLUE, "stroke-width": sw, class: "stroke" }));
    } else {
      const dash = a.kind === "afm_fused" || a.kind === "se_frame" ? `${8 * k} ${5 * k}` : null;
      g.append(sv("rect", { x, y, width: a.w_px, height: a.h_px, class: "halo", "stroke-width": sw + 3 * k }),
        sv("rect", { x, y, width: a.w_px, height: a.h_px, fill: "rgba(37,125,224,0.07)", stroke: BLUE, "stroke-width": sw, "stroke-dasharray": dash, class: "stroke" }));
      if (a.kind === "afm_fused" && a.n_lines) {
        for (let i = 1; i <= a.n_lines; i++) {
          const yy = y + (a.h_px * i) / (a.n_lines + 1);
          g.append(sv("line", { x1: x, x2: x + a.w_px, y1: yy, y2: yy, stroke: BLUE, "stroke-width": 1.4 * k, "stroke-opacity": 0.9 }));
        }
      }
      if (a.kind === "afm_line") g.append(sv("line", { x1: x, x2: x + a.w_px, y1: a.v, y2: a.v, stroke: BLUE, "stroke-width": 1.6 * k }));
    }
    const lab = labelAll ? `#${a.n} · ${num(a.time_min, 1)} min` : `#${a.n}`;
    const fs = 14 * k;
    let tx, ty;
    if (a.kind === "afm_line") {          // label at the right end of the profile, so stacked profiles stay readable
      tx = Math.min(x + a.w_px + 5 * k, m.grid.nx - (labelAll ? 105 : 30) * k);
      ty = Math.min(Math.max(a.v + fs * 0.35, fs + 2 * k), m.grid.ny - 3 * k);
    } else {
      const above = y - 5 * k >= fs + 2 * k;
      ty = above ? y - 5 * k : Math.min(y + a.h_px + fs + 3 * k, m.grid.ny - 3 * k);
      tx = Math.min(Math.max(x, 3 * k), m.grid.nx - (labelAll ? 105 : 30) * k);
    }
    g.append(sv("text", { x: tx, y: ty, "font-size": fs, class: "lbl", "stroke-width": 3.5 * k }, lab));
    g.append(sv("title", {}, `${a.label}: ${num(a.time_min, 1)} min`));
    gB.append(g);
  }
  // features served by a box but outside the top 10: small blue dots
  // markers go to the feature's site point (mu, mv: inside its mask), not to the centroid (u, v)
  for (const r of P.served_extra) {
    const mx = r.mu ?? r.u, my = r.mv ?? r.v;
    const g = sv("g", { class: "mk", "data-id": r.id });
    g.append(sv("circle", { cx: mx, cy: my, r: 5 * k, fill: BLUE, stroke: "#fff", "stroke-width": 1.5 * k }),
      sv("title", {}, `${r.id} (${r.kind}), rank ${r.rank}`));
    g.addEventListener("click", () => openCard(r.id));
    gM.append(g);
  }
  // ranked markers, numbered; blue = inside a recommended box, white = not (e.g. already in AFM)
  const R = 11.5 * k;
  for (const r of [...P.ranked].reverse()) {
    const served = r.served_by.length > 0;
    const mx = r.mu ?? r.u, my = r.mv ?? r.v;
    const g = sv("g", { class: "mk" + (S.selected === r.id ? " sel" : ""), "data-id": r.id, "data-u": mx, "data-v": my });
    if (S.selected === r.id) {
      g.append(sv("rect", { x: r.bbox[0] - 2 * k, y: r.bbox[1] - 2 * k, width: r.bbox[2] + 4 * k, height: r.bbox[3] + 4 * k,
        fill: "none", stroke: "#fff", "stroke-width": 3.5 * k }),
        sv("rect", { x: r.bbox[0] - 2 * k, y: r.bbox[1] - 2 * k, width: r.bbox[2] + 4 * k, height: r.bbox[3] + 4 * k,
          fill: "none", stroke: INK, "stroke-width": 1.6 * k, "stroke-dasharray": `${4 * k} ${3 * k}` }));
    }
    g.append(sv("circle", { class: "ring", cx: mx, cy: my, r: R + 3.5 * k, "stroke-width": 2.5 * k }),
      sv("circle", { class: "dot", cx: mx, cy: my, r: R, fill: served ? BLUE : "#fff", stroke: served ? "#fff" : INK, "stroke-width": 1.8 * k }),
      sv("text", { x: mx, y: my + 0.5 * k, "font-size": 12.5 * k, fill: served ? "#fff" : INK }, String(r.rank)),
      sv("title", {}, `#${r.rank} ${r.id} (${r.kind}); P(match) ${num(r.p_match, 2)}`));
    g.addEventListener("click", () => openCard(r.id));
    gM.append(g);
  }
  if (P.ranked.length) {
    const keyEl = el("span", { class: "key" },
      el("span", {}, svgDot(BLUE, "#fff"), "inside a recommended box"),
      el("span", {}, svgDot("#fff", INK), "not boxed"),
      el("span", {}, svgDash(), "existing AFM scan"));
    const cap = $("caption");
    const old = cap.querySelector(".key"); if (old) old.remove();
    cap.prepend(keyEl);
  }
}
function svgDot(fill, stroke) {
  return sv("svg", { width: 16, height: 16, viewBox: "0 0 16 16" }, sv("circle", { cx: 8, cy: 8, r: 6.5, fill, stroke, "stroke-width": 1.6 }));
}
function svgDash() {
  return sv("svg", { width: 26, height: 10, viewBox: "0 0 26 10" }, sv("line", { x1: 1, x2: 25, y1: 5, y2: 5, stroke: "#000", "stroke-width": 4, "stroke-opacity": 0.55 }),
    sv("line", { x1: 1, x2: 25, y1: 5, y2: 5, stroke: "#fff", "stroke-width": 2, "stroke-dasharray": "5 3" }));
}

function drawScale(g, m, k) {
  const fieldUm = m.grid.nx * m.grid.px_um;
  const nice = [0.5, 1, 2, 5, 10, 20, 50, 100];
  let L = nice[0];
  for (const n of nice) if (n <= fieldUm * 0.22) L = n;
  const Lpx = L / m.grid.px_um;
  const x0 = m.grid.nx - Lpx - 22 * k, y0 = m.grid.ny - 22 * k;
  g.append(sv("line", { x1: x0, x2: x0 + Lpx, y1: y0, y2: y0, stroke: "#000", "stroke-width": 8 * k, "stroke-opacity": 0.6 }),
    sv("line", { x1: x0, x2: x0 + Lpx, y1: y0, y2: y0, stroke: "#fff", "stroke-width": 5 * k }),
    sv("text", { x: x0 + Lpx / 2, y: y0 - 9 * k, "font-size": 15 * k, "text-anchor": "middle", fill: "#fff", stroke: "#000",
      "stroke-width": 3.5 * k, "stroke-opacity": 0.75, style: "paint-order:stroke;font-weight:700" }, `${L} µm`));
  g.setAttribute("data-length-um", L); g.setAttribute("data-length-px", Lpx);
}

// ------------------------------------------------------------------ thickness gauge (polymer fields)
function renderGauge() {
  const card = $("gaugecard"), G = S.meta[S.field].gauge;
  if (!G) { card.hidden = true; card.replaceChildren(); return; }
  card.hidden = false;
  const F = G.fit, W = 440, H = 300, L = 58, R = 14, T = 12, B = 46;
  const pw = W - L - R, ph = H - T - B, n = G.bins;
  const [x0, x1] = G.x_range, [y0, y1] = G.y_range;
  const X = (x) => L + ((x - x0) / (x1 - x0)) * pw, Y = (y) => T + ph - ((y - y0) / (y1 - y0)) * ph;
  let mx = 0;
  for (const row of G.counts) for (const c of row) mx = Math.max(mx, c);
  const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "AFM height against BSD sum contrast" });
  svg.append(sv("rect", { x: L, y: T, width: pw, height: ph, fill: "#fafaf9", stroke: "#c2c2c2" }));
  const cw = pw / n, ch = ph / n;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const c = G.counts[j][i];
    if (!c) continue;
    const t = Math.log1p(c) / Math.log1p(mx);
    const g = Math.round(235 - 200 * t);
    svg.append(sv("rect", { x: L + i * cw, y: T + ph - (j + 1) * ch, width: cw + 0.3, height: ch + 0.3, fill: `rgb(${g},${g},${g})` },
      sv("title", {}, `${c} pixels`)));
  }
  for (const v of [-6, -3, 0, 3, 6]) {
    svg.append(sv("line", { x1: X(v), x2: X(v), y1: T + ph, y2: T + ph + 4, stroke: "#8a8a8a" }),
      sv("text", { x: X(v), y: T + ph + 17, "text-anchor": "middle" }, num(v, 0)));
  }
  for (const v of [-60, -30, 0, 30, 60]) {
    svg.append(sv("line", { x1: L - 4, x2: L, y1: Y(v), y2: Y(v), stroke: "#8a8a8a" }),
      sv("text", { x: L - 7, y: Y(v) + 4, "text-anchor": "end" }, num(v, 0)));
  }
  svg.append(sv("text", { x: L + pw / 2, y: H - 6, "text-anchor": "middle" }, "BSD sum contrast (%)"),
    sv("text", { x: 13, y: T + ph / 2, "text-anchor": "middle", transform: `rotate(-90 13 ${T + ph / 2})` }, "AFM height (nm)"));
  // fitted line through the means, clipped to the plot
  const s = F.nm_per_percent, xa = Math.max(x0, (y1 - G.y_mean) / s + G.x_mean), xb = Math.min(x1, (y0 - G.y_mean) / s + G.x_mean);
  const ya = G.y_mean + s * (xa - G.x_mean), yb = G.y_mean + s * (xb - G.x_mean);
  svg.append(sv("line", { x1: X(xa), y1: Y(ya), x2: X(xb), y2: Y(yb), stroke: "#fff", "stroke-width": 5 }),
    sv("line", { x1: X(xa), y1: Y(ya), x2: X(xb), y2: Y(yb), stroke: BLUE, "stroke-width": 2.2 }));
  const lx = X(1.2), ly = Y(G.y_mean + s * (1.2 - G.x_mean));
  svg.append(sv("text", { x: lx + 8, y: ly - 4, style: "fill:#0f4a96;font-weight:700;paint-order:stroke;stroke:#fafaf9;stroke-width:4px" },
    `${num(s, 1)} nm per 1 %`));
  card.replaceChildren(el("h2", {}, "BSD sum against AFM height"),
    el("div", { id: "gauge" }, svg),
    el("div", { class: "small" },
      `Fit: ${num(s, 2)} nm per 1 % (95 % CI ${num(F.ci95_nm_per_percent[0], 2)} to ${num(F.ci95_nm_per_percent[1], 2)}), r = ${num(F.r, 2)}, ` +
      `effective n ${num(F.n_eff, 0)} of ${F.n_pixels.toLocaleString()} pixels; ${num(G.without_dominant_feature, 2)} nm per 1 % without the dominant feature.`),
    el("div", { class: "small muted", style: "margin-top:4px" },
      `Both maps band-passed to ${F.band_um[0]}-${F.band_um[1]} µm, inside the AFM scan. Darker cells hold more pixels (log scale). ` +
      `This is one fit. Other defensible choices (pixel set, regression direction, per feature) give 4.5 to 11 nm per 1 %, ` +
      `and the soft phase is 2.1 % darker than its height explains, so this is a relative height reading, not a thickness measurement ` +
      `(docs/findings/metrics.md, section 4.1). Source: ${G.source}.`));
}

// ------------------------------------------------------------------ evidence card
async function openCard(fid, keep) {
  S.selected = fid;
  drawOverlays();
  for (const tr of document.querySelectorAll("table.ranked tr.row")) tr.classList.toggle("sel", tr.dataset.id === fid);
  const p = S.params || {};
  const qs = new URLSearchParams({ field: S.field, id: fid });
  if (S.plan && S.plan.field === S.field && p.text) {
    qs.set("text", p.text); qs.set("current", p.field || S.field); qs.set("afm_mode", p.afm_mode || "use");
    if (p.budget_min) qs.set("budget_min", p.budget_min);
  }
  try {
    S.card = await api("/api/feature?" + qs.toString());
  } catch (e) { S.card = { error: String(e.message || e) }; }
  renderCard();
  if (!keep) $("rightcol").scrollTop = 0;
}

function whyFor(why, fid) {   // the clauses of a planner "why" string that concern one feature
  const parts = String(why || "").split("; ");
  const i = parts.findIndex((p) => p.includes(fid));
  if (i < 0) return null;
  const out = [parts[i]];
  for (let j = i + 1; j < parts.length; j++) {
    if (/predicts|more features|uniformly|fused|also |^\+/.test(parts[j]) || /_\d{4}\b/.test(parts[j]) && !parts[j].includes(fid)) break;
    out.push(parts[j]);
  }
  return out.join("; ");
}

function renderCard() {
  const box = $("evcard");
  const C = S.card;
  box.replaceChildren();
  if (!C || C.field !== S.field) {
    box.append(el("div", { class: "placeholder" }, el("p", {}, el("strong", {}, "Evidence card")),
      el("p", { class: "muted" }, "Click a numbered marker on the image, or a row in the ranked list, to see why the pipeline calls that feature topography, composition, both or undetermined.")));
    return;
  }
  if (C.error) { box.append(el("p", {}, C.error)); return; }
  const rk = S.plan && S.plan.field === C.field ? S.plan.ranked.concat(S.plan.served_extra).find((r) => r.id === C.id) : null;
  box.append(el("div", { class: "ehead" },
    el("div", {}, el("span", { class: "t" }, (rk ? `#${rk.rank}  ` : "") + C.kind.replace(/_/g, " ")),
      el("span", { class: "k" }, `  ${C.id}`)),
    el("button", { type: "button", class: "closex", title: "Close", onclick: () => { S.selected = null; S.card = null; renderCard(); drawOverlays(); } }, "×")));
  const sz = C.size;
  box.append(el("div", { class: "vsub" }, `${num(sz.equiv_diam_um, 2)} µm across (equivalent diameter), ${num(sz.area_um2, 2)} µm²` +
    (sz.elongation && sz.elongation > 1.5 ? `, elongation ${num(sz.elongation, 1)}` : "") +
    (C.eds_class && C.eds_class !== "nan" && C.eds_class !== "None" ? `; EDS class: ${C.eds_class}` + (C.eds_prob !== null ? ` (P ${num(C.eds_prob, 2)})` : "") : "")));
  // verdict
  const V = C.verdict;
  const vb = el("div", { class: "verdict" },
    el("div", { class: "vword" }, V.cause),
    el("div", { class: "vsub" }, (C.kind === "matrix" ? "Matrix row: the reference level, so no verdict is made. "
      : V.cause === "undetermined" ? `No cause reaches P ≥ ${V.threshold}. ` : `P(stated verdict) ${num(V.confidence, 2)}. `) +
      `Relief Pₜ ${num(V.p_T, 2)}, material differs Pᴄ ${num(V.p_C, 2)}; a cause is established at P ≥ ${V.threshold}.` +
      (V.basis ? ` Basis: ${V.basis}.` : "")));
  const bars = el("div", { class: "pbars" });
  for (const p of V.probs) {
    bars.append(el("span", {}, p.cause), el("div", { class: "pbar" + (p.cause === V.cause ? " win" : "") },
      el("div", { style: `width:${(100 * (p.p || 0)).toFixed(1)}%` }), el("span", { class: "thr", title: "0.8" })),
      el("span", { class: "num" }, num(p.p, 2)));
  }
  vb.append(bars);
  if (V.composition_tested === "False" && V.p_C !== null && Math.abs(V.p_C - 0.5) < 1e-6) {
    vb.append(el("div", { class: "vsub" }, `Composition was not testable here, so its probability stays at the 0.5 prior and the four-way split ` +
      `shares relief between “topography” and “both”. The verdict rests on relief alone (Pₜ ${num(V.p_T, 2)}).`));
  } else if (V.relief_tested === "False" && V.p_T !== null && Math.abs(V.p_T - 0.5) < 1e-6) {
    vb.append(el("div", { class: "vsub" }, `Relief was not testable here, so its probability stays at the 0.5 prior; the verdict rests on composition alone (Pᴄ ${num(V.p_C, 2)}).`));
  }
  box.append(vb);
  if (C.flags.length) box.append(el("div", { class: "caution" }, el("b", {}, "Caution"), el("ul", {}, C.flags.map((f) => el("li", {}, txt(f))))));
  // next measurement
  box.append(el("h3", {}, "Recommended next measurement"));
  if (!C.next) box.append(el("div", { class: "next none" }, "Submit a request: the plan decides what to measure here."));
  else if (C.next.kind === "action") {
    box.append(el("div", { class: "next" }, C.next.actions.map((a) => {
      const focus = whyFor(a.why, C.id);
      return el("div", {}, el("strong", {}, `#${a.n} ${txt(a.label)}, ${num(a.time_min, 1)} min. `),
        focus ? el("span", {}, txt(focus) + ".") : null,
        el("details", { class: "notes" }, el("summary", {}, "Full reasoning for this box"), el("div", { class: "small" }, txt(a.why))));
    })));
  } else box.append(el("div", { class: "next none" }, txt(C.next.text)));
  // crops
  box.append(el("h3", {}, `The feature in every channel` + (C.crop_width_um ? ` (crops ${num(C.crop_width_um, 1)} µm wide)` : "")));
  const tiles = el("div", { class: "tiles" });
  for (const t of C.tiles) {
    let body;
    if (t.state === "ok") body = el("img", { src: t.url, alt: `${t.label} crop` });
    else body = el("div", { class: "na", title: t.reason }, t.state);
    let rg = "";
    if (t.range && t.range.unit === "nm") rg = `${num(t.range.lo, 0)} to ${num(t.range.hi, 0)} nm` + (t.range.shared === "afm_height" && t.id === "bsd_height" ? " (AFM scale)" : "");
    else if (t.range && t.range.unit === "% contrast") rg = `${num(t.range.lo, 1)} to ${num(t.range.hi, 1)} %`;
    tiles.append(el("div", { class: "tile" }, body, el("span", { class: "nm" }, t.label), el("span", { class: "rg" }, rg)));
  }
  box.append(tiles, el("div", { class: "small muted", style: "margin-top:4px" }, "White outline: the feature's mask. Heights about the crop median; BSD height and AFM share one color scale."));
  // values
  if (C.paired.length) {
    const t = el("table", { class: "vals" }, el("tr", {}, el("th", {}, "Height measure"), el("th", {}, "BSD (fast, predicted)"), el("th", {}, "AFM (slow, measured)")));
    for (const r of C.paired) {
      t.append(el("tr", {}, el("td", {}, txt(r.label)), el("td", { class: r.bsd === null ? "na" : "" }, r.bsd === null ? "n/a" : pm(r.bsd, r.bsd_sigma, r.unit)),
        el("td", { class: r.afm === null ? "na" : "" }, r.afm === null ? "not covered" : pm(r.afm, r.afm_sigma, r.unit))));
    }
    box.append(el("h3", {}, "Measured values ± 1σ"), t);
  }
  if (C.single.length) {
    const t = el("table", { class: "vals" });
    for (const r of C.single) t.append(el("tr", {}, el("td", {}, r.label), el("td", {}, r.text !== undefined ? r.text : pm(r.value, r.sigma, r.unit))));
    if (!C.paired.length) box.append(el("h3", {}, "Measured values ± 1σ"));
    box.append(t);
  }
  // evidence lines
  const ev = el("ul", { class: "ev" });
  for (const e of C.evidence) {
    ev.append(el("li", {}, el("span", { class: "qq" }, e.question === "relief" ? "Relief?" : e.question === "composition" ? "Material?" : ""), txt(e.text)));
  }
  box.append(el("h3", {}, "Evidence, channel by channel (likelihood ratios)"), ev);
  box.append(el("div", { class: "src" }, `Source: ${C.source}; crops from outputs/demo (scripts/demo/build_assets.py).`));
}

init().catch((e) => { document.body.prepend(el("div", { class: "clar" }, "Failed to start: " + e.message)); });
