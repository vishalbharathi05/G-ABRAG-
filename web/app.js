"use strict";
/* G-ABRAG project site. All numbers come from data.json / rows_*.json, exported from the
   project's result files by scripts/97_export_web.py. Grounding (g_lex), the calibrator's
   probability, and the in-browser training are computed live here. */

/* =================================================================== utilities */
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const fmt = (x, d = 3) => (x === null || x === undefined || Number.isNaN(x)) ? "–" : Number(x).toFixed(d);
const pct = (x, d = 1) => (x === null || x === undefined || Number.isNaN(x)) ? "–" : (100 * x).toFixed(d) + "%";
const sgn = (x, d = 1) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);
const sigmoid = z => 1 / (1 + Math.exp(-z));
const clamp01 = v => Math.max(0, Math.min(1, v));
const REDUCED = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = ms => new Promise(r => setTimeout(r, REDUCED ? Math.min(ms, 60) : ms));

/* ---- text processing: mirrors gabrag/metrics.normalize and gabrag/signals.g_lex ---- */
const PUNCT = new Set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~".split(""));
function normalize(s) {
  s = String(s).toLowerCase();
  let o = "";
  for (const ch of s) if (!PUNCT.has(ch)) o += ch;
  o = o.replace(/\b(a|an|the)\b/g, " ");
  return o.split(/\s+/).filter(Boolean).join(" ");
}
function tokens(text) {           // normalised tokens with the char range of their source word
  const out = []; const re = /\S+/g; let m;
  while ((m = re.exec(text))) for (const t of normalize(m[0]).split(" ").filter(Boolean)) out.push({t, s: m.index, e: m.index + m[0].length});
  return out;
}
function gLex(answer, passages, slack = 2) {
  const a = normalize(answer).split(" ").filter(Boolean);
  const res = {value: 0, exact: false, pi: -1, s: 0, e: 0};
  if (!a.length) return res;
  const need = new Map(); for (const t of a) need.set(t, (need.get(t) || 0) + 1);
  const L = a.length, needle = " " + a.join(" ") + " ";
  passages.forEach((p, pi) => {
    if (res.exact) return;
    const toks = tokens(p), n = toks.length; if (!n) return;
    const words = toks.map(x => x.t), joined = " " + words.join(" ") + " ";
    const at = joined.indexOf(needle);
    if (at >= 0) {
      const st = joined.slice(0, at + 1).split(" ").filter(Boolean).length;
      Object.assign(res, {value: 1, exact: true, pi, s: toks[st].s, e: toks[st + L - 1].e});
      return;
    }
    for (let w = L; w <= L + slack; w++) {
      const W = Math.min(w, n), win = new Map(); let ov = 0;
      for (let i = 0; i < n; i++) {
        const t = words[i];
        if (need.has(t) && (win.get(t) || 0) < need.get(t)) ov++;
        win.set(t, (win.get(t) || 0) + 1);
        if (i >= W) { const o = words[i - W]; win.set(o, win.get(o) - 1); if (need.has(o) && win.get(o) < need.get(o)) ov--; }
        if (i >= W - 1 && ov) { const f1 = 2 * ov / (W + L); if (f1 > res.value + 1e-12) Object.assign(res, {value: f1, pi, s: toks[i - W + 1].s, e: toks[i].e}); }
      }
      if (W === n) break;
    }
  });
  return res;
}
const highlight = (text, s, e) => esc(text.slice(0, s)) + "<mark>" + esc(text.slice(s, e)) + "</mark>" + esc(text.slice(e));

/* ---- metrics ---- */
function auroc(scores, labels) {
  const idx = scores.map((s, i) => i).sort((a, b) => scores[a] - scores[b]);
  const ranks = new Array(scores.length);
  for (let i = 0; i < idx.length;) {
    let j = i; while (j + 1 < idx.length && scores[idx[j + 1]] === scores[idx[i]]) j++;
    const r = (i + j) / 2 + 1; for (let k = i; k <= j; k++) ranks[idx[k]] = r; i = j + 1;
  }
  let np = 0, sp = 0; labels.forEach((y, i) => { if (y) { np++; sp += ranks[i]; } });
  const nn = labels.length - np; if (!np || !nn) return NaN;
  return (sp - np * (np + 1) / 2) / (np * nn);
}
function eceOf(p, y, bins = 15) {
  const B = Array.from({length: bins}, () => ({n: 0, c: 0, a: 0}));
  p.forEach((v, i) => { const b = Math.min(bins - 1, Math.floor(clamp01(v) * bins)); B[b].n++; B[b].c += v; B[b].a += y[i]; });
  let e = 0; B.forEach(b => { if (b.n) e += b.n / p.length * Math.abs(b.a / b.n - b.c / b.n); });
  return {ece: e, bins: B.filter(b => b.n >= 5).map(b => ({conf: b.c / b.n, acc: b.a / b.n, n: b.n}))};
}
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;

/* ---- svg helpers ---- */
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag); let style = "";
  for (const k in attrs) {
    const v = attrs[k];
    if ((k === "fill" || k === "stroke") && String(v).startsWith("var(")) style += `${k}:${v};`;
    else if (k === "style") style += v;
    else e.setAttribute(k, v);
  }
  if (style) e.setAttribute("style", style);
  if (parent) parent.appendChild(e);
  return e;
}
const txt = (parent, x, y, s, attrs = {}) => { const t = el("text", {x, y, ...attrs}, parent); t.textContent = s; return t; };
function clear(svg) { while (svg.firstChild) svg.removeChild(svg.firstChild); }
function axes(svg, box, x0, x1, y0, y1, xt, yt, xl, yl, xf = v => v, yf = v => v) {
  const sx = v => box.l + (v - x0) / (x1 - x0) * box.w, sy = v => box.t + box.h - (v - y0) / (y1 - y0) * box.h;
  for (const v of yt) { el("line", {x1: box.l, x2: box.l + box.w, y1: sy(v), y2: sy(v), stroke: "var(--line)"}, svg); txt(svg, box.l - 8, sy(v) + 4, yf(v), {"text-anchor": "end"}); }
  for (const v of xt) txt(svg, sx(v), box.t + box.h + 18, xf(v), {"text-anchor": "middle"});
  if (xl) txt(svg, box.l + box.w / 2, box.t + box.h + 36, xl, {"text-anchor": "middle"});
  if (yl) txt(svg, 12, box.t + box.h / 2, yl, {transform: `rotate(-90 12 ${box.t + box.h / 2})`, "text-anchor": "middle"});
  return {sx, sy};
}
/* semicircle gauge with a needle; builds itself on first use */
function gauge(svg, v, tau, color) {
  if (!svg._g) {
    const d = "M20 100 A80 80 0 0 1 180 100";
    el("path", {d, fill: "none", style: "stroke:color-mix(in srgb,var(--ink) 12%,transparent)", "stroke-width": 16, "stroke-linecap": "round"}, svg);
    const val = el("path", {d, fill: "none", stroke: color, "stroke-width": 16, "stroke-linecap": "round"}, svg);
    val.style.transition = "stroke-dasharray .6s cubic-bezier(.2,.8,.2,1)";
    const tick = el("line", {"stroke-width": 3, stroke: "var(--ink)"}, svg);
    const needle = el("g", {}, svg);
    el("line", {x1: 100, y1: 100, x2: 100, y2: 36, stroke: "var(--ink)", "stroke-width": 3.5, "stroke-linecap": "round"}, needle);
    el("circle", {cx: 100, cy: 100, r: 7, fill: "var(--ink)"}, svg);
    needle.style.transformOrigin = "100px 100px"; needle.style.transformBox = "view-box";
    needle.style.transition = "transform .6s cubic-bezier(.2,.8,.2,1)";
    svg._g = {val, tick, needle};
  }
  const L = Math.PI * 80, g = svg._g, vv = clamp01(v);
  g.val.style.strokeDasharray = `${L * vv} ${L}`;
  const a = Math.PI * (1 - tau);
  g.tick.setAttribute("x1", 100 + 64 * Math.cos(a)); g.tick.setAttribute("y1", 100 - 64 * Math.sin(a));
  g.tick.setAttribute("x2", 100 + 96 * Math.cos(a)); g.tick.setAttribute("y2", 100 - 96 * Math.sin(a));
  g.needle.style.transform = `rotate(${-90 + 180 * vv}deg)`;
}
/* grow a bar from its base with a transform (works in every browser) */
function grow(r, origin, delay = 0) {
  if (REDUCED) return;
  r.style.transformBox = "fill-box"; r.style.transformOrigin = origin;
  r.style.transform = origin.includes("bottom") ? "scaleY(0)" : "scaleX(0)";
  requestAnimationFrame(() => requestAnimationFrame(() => { r.style.transition = `transform .7s cubic-bezier(.2,.8,.2,1) ${delay}ms`; r.style.transform = "none"; }));
}
function countUp(node, to, dec = 3, prefix = "", suffix = "") {
  const from = parseFloat(node.dataset.v || "0"); node.dataset.v = to;
  if (REDUCED) { node.textContent = prefix + to.toFixed(dec) + suffix; return; }
  const t0 = performance.now(), D = 700;
  const step = t => { const k = Math.min(1, (t - t0) / D), e = 1 - Math.pow(1 - k, 3); node.textContent = prefix + (from + (to - from) * e).toFixed(dec) + suffix; if (k < 1) requestAnimationFrame(step); };
  requestAnimationFrame(step);
}

/* ---- policies over the three rounds ---- */
function stopIndex(vals, tau) { for (let t = 0; t < vals.length; t++) if (vals[t] >= tau) return t; return vals.length - 1; }
function runPolicies(q, S) {
  const hand = q.iters.map(x => x.conf_hand), p = q.iters.map(x => x.p);
  const tb = stopIndex(hand, S.tau.baseline), tg = stopIndex(p, S.tau.gabrag), tbest = stopIndex(p, S.tau.gabrag_best);
  let best = 0; for (let t = 1; t <= tbest; t++) if (p[t] > p[best]) best = t;
  return {baseline: {stop: tb, pick: tb}, gabrag: {stop: tg, pick: tg}, best: {stop: tbest, pick: best}};
}
/* lowest cut-off whose answered set reaches the target accuracy */
function coverageAt(scores, y, target) {
  const idx = scores.map((s, i) => i).sort((a, b) => scores[b] - scores[a]);
  let best = {cov: 0, acc: null, thr: null}, hit = 0;
  for (let k = 0; k < idx.length; k++) {
    hit += y[idx[k]];
    if (k + 1 < idx.length && scores[idx[k + 1]] === scores[idx[k]]) continue;
    const acc = hit / (k + 1);
    if (acc >= target) best = {cov: (k + 1) / idx.length, acc, thr: scores[idx[k]]};
  }
  return best;
}

/* =================================================================== data */
let DATA = null;
const ROWS = {};
function loadRows(key) {
  if (!ROWS[key]) ROWS[key] = fetch(`rows_${key}.json`).then(r => { if (!r.ok) throw new Error(r.status); return r.json(); });
  return ROWS[key];
}
const SIGCOL = {S1: "var(--v)", S2: "var(--b)", S2star: "var(--g)", S3: "var(--sky)", g_lex: "var(--hl)", g_nli: "var(--pink)", exact: "var(--lime)", K: "var(--muted)"};
const SIGNAME = {S1: "S₁ certainty", S2: "S₂ embedding", S2star: "S₂* grounding", S3: "S₃ spread", g_lex: "g_lex span", g_nli: "g_nli entail", exact: "exact match", K: "K passages"};
function fillSelect(sel, onChange) {
  sel.innerHTML = DATA.settings.map((S, i) => `<option value="${i}">${esc(S.label)}</option>`).join("");
  if (onChange) sel.addEventListener("input", onChange);
}
function settingTabs(host, onPick, idp) {
  host.innerHTML = "";
  DATA.settings.forEach((S, i) => {
    const b = document.createElement("button");
    b.className = "btn small"; b.type = "button"; b.id = idp + i; b.textContent = S.label; b.setAttribute("aria-pressed", String(i === 0));
    b.onclick = () => { [...host.children].forEach((c, j) => c.setAttribute("aria-pressed", String(j === i))); onPick(i); };
    host.appendChild(b);
  });
}

fetch("data.json").then(r => r.json()).then(d => { DATA = d; boot(); }).catch(err => {
  $("swTitle").textContent = "The data could not be loaded (" + err.message + "). Reload the page to try again.";
});

function boot() {
  const safe = (name, f) => { try { f(); } catch (e) { console.error(name, e); } };
  safe("nav", navInit);
  safe("swarm", swarmInit);
  safe("signals", signalsChart);
  safe("rel", () => { settingTabs($("relTabs"), i => relChart(i), "relt"); relChart(0); });
  safe("pipe", pipeInit);
  safe("demo", demoInit);
  safe("game", gameInit);
  safe("lab", labInit);
  safe("pg", playgroundInit);
  safe("results", () => { settingTabs($("resTabs"), i => results(i), "rest"); results(0); publicChart(); });
  safe("chat", chatInit);
  safe("cost", costInit);
  safe("copy", copyInit);
  safe("tour", tourInit);
}

/* =================================================================== nav */
function navInit() {
  const prog = $("prog");
  const onScroll = () => { const h = document.documentElement; prog.style.width = (100 * h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight)) + "%"; };
  addEventListener("scroll", onScroll, {passive: true}); onScroll();
  const links = [...document.querySelectorAll("#nav a")];
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver(es => es.forEach(e => {
      if (e.isIntersecting) links.forEach(a => a.classList.toggle("on", a.getAttribute("href") === "#" + e.target.id));
    }), {rootMargin: "-40% 0px -55% 0px"});
    document.querySelectorAll("section[id]").forEach(s => io.observe(s));
  }
}

/* =================================================================== hero swarm */
const SW = {mode: "p", tau: 0.5, set: 0, rows: null, dots: [], hover: -1, t0: 0, drag: false};
const SWC = {W: 1200, H: 720, l: 50, r: 50, t: 50, b: 92, R: 7};
function swarmInit() {
  fillSelect($("swSet"), () => { SW.set = +$("swSet").value; swarmLoad(); });
  document.querySelectorAll("#swMode button").forEach(b => b.onclick = () => swarmMode(b.dataset.m));
  $("swTau").addEventListener("input", () => { SW.tau = +$("swTau").value; swarmStats(); swarmDraw(); });
  const cv = $("swarm");
  const toScore = ev => { const r = cv.getBoundingClientRect(); const x = (ev.clientX - r.left) / r.width * SWC.W; return clamp01((x - SWC.l) / (SWC.W - SWC.l - SWC.r)); };
  cv.addEventListener("pointerdown", ev => { SW.drag = true; cv.setPointerCapture(ev.pointerId); SW.tau = Math.round(toScore(ev) * 100) / 100; $("swTau").value = SW.tau; swarmStats(); swarmDraw(); });
  cv.addEventListener("pointermove", ev => {
    if (SW.drag) { SW.tau = Math.round(toScore(ev) * 100) / 100; $("swTau").value = SW.tau; swarmStats(); swarmDraw(); return; }
    swarmHover(ev);
  });
  cv.addEventListener("pointerup", () => { SW.drag = false; });
  cv.addEventListener("pointerleave", () => { SW.hover = -1; $("swTip").style.opacity = 0; swarmDraw(); });
  swarmLoad();
}
function swarmMode(m) {
  SW.mode = m;
  document.querySelectorAll("#swMode button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.m === m)));
  SW.tau = m === "hand" ? 0.6 : 0.5; $("swTau").value = SW.tau;
  swarmTargets(true); swarmStats();
}
function swarmLoad() {
  const S = DATA.settings[SW.set];
  loadRows(S.key).then(R => {
    SW.rows = R; const n = R.test.q.length;
    $("swTitle").textContent = `${n} real test answers (${S.label}) · one dot each · hover or drag`;
    SW.dots = Array.from({length: n}, (_, i) => ({i, x: SWC.W / 2, y: SWC.H / 2 - 20, fx: SWC.W / 2, fy: SWC.H / 2, tx: 0, ty: 0, delay: 0}));
    swarmTargets(true); swarmStats();
  }).catch(e => { $("swTitle").textContent = "Could not load the answers: " + e.message; });
}
function swarmScores() { const R = SW.rows.test; return (SW.mode === "p" ? R.p : R.hand).map(r => r[0]); }
function swarmTargets(animate) {
  const sc = swarmScores(), {W, H, l, r, t, b, R} = SWC, pw = W - l - r, ph = H - t - b, cy = t + ph / 2;
  const cw = 2 * R + 1, ncol = Math.floor(pw / cw) + 1, cols = Array.from({length: ncol}, () => []);
  sc.forEach((s, i) => cols[Math.min(ncol - 1, Math.floor(clamp01(s) * pw / cw))].push(i));
  // mirrored histogram: right answers stack upwards from the midline, wrong answers downwards
  cols.forEach((list, c) => {
    const up = list.filter(i => SW.rows.test.y[i][0]).sort((a, b2) => sc[a] - sc[b2]);
    const dn = list.filter(i => !SW.rows.test.y[i][0]).sort((a, b2) => sc[a] - sc[b2]);
    const sp = Math.min(2 * R + 1, (ph / 2 - R - 4) / Math.max(1, up.length, dn.length));
    [[up, -1], [dn, 1]].forEach(([arr, dir]) => arr.forEach((i, k) => {
      const d = SW.dots[i];
      d.fx = d.x; d.fy = d.y; d.tx = l + c * cw + cw / 2; d.ty = cy + dir * (R + 3 + k * sp); d.delay = (d.tx - l) / pw * 350 + (k % 9) * 14;
    }));
  });
  SW.t0 = performance.now();
  if (!animate || REDUCED) { SW.dots.forEach(d => { d.x = d.tx; d.y = d.ty; }); swarmDraw(); return; }
  const D = 900;
  const frame = now => {
    let busy = false;
    SW.dots.forEach(d => {
      const k = Math.max(0, Math.min(1, (now - SW.t0 - d.delay) / D)); if (k < 1) busy = true;
      const e = k < .5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
      d.x = d.fx + (d.tx - d.fx) * e; d.y = d.fy + (d.ty - d.fy) * e;
    });
    swarmDraw(); if (busy) requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
function swarmDraw() {
  const cv = $("swarm"), ctx = cv.getContext("2d"), {W, H, l, r, t, b, R} = SWC, pw = W - l - r;
  ctx.clearRect(0, 0, W, H);
  if (!SW.rows) return;
  const xt = l + SW.tau * pw;
  // answered region
  const grad = ctx.createLinearGradient(xt, 0, W - r, 0);
  grad.addColorStop(0, "rgba(255,197,61,.13)"); grad.addColorStop(1, "rgba(255,197,61,.02)");
  ctx.fillStyle = grad; ctx.fillRect(xt, t - 20, W - r - xt, H - t - b + 40);
  // midline labels
  const cy = t + (H - t - b) / 2;
  ctx.strokeStyle = "rgba(255,255,255,.18)"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(l, cy); ctx.lineTo(W - r, cy); ctx.stroke();
  ctx.font = "600 20px 'IBM Plex Mono', monospace"; ctx.textAlign = "left";
  ctx.fillStyle = "#43d88a"; ctx.fillText("▲ right answers", l + 4, t - 4);
  ctx.fillStyle = "#ff6b82"; ctx.fillText("▼ wrong answers", l + 4, H - b + 4);
  // axis
  ctx.strokeStyle = "rgba(255,255,255,.25)"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(l, H - b + 22); ctx.lineTo(W - r, H - b + 22); ctx.stroke();
  ctx.fillStyle = "#bdb7e8"; ctx.font = "500 22px 'IBM Plex Mono', monospace"; ctx.textAlign = "center";
  for (const v of [0, .2, .4, .6, .8, 1]) { const x = l + v * pw; ctx.fillRect(x - 1, H - b + 16, 2, 12); ctx.fillText(v.toFixed(1), x, H - b + 56); }
  ctx.fillText(SW.mode === "p" ? "G-ABRAG p(correct) of the first-round answer" : "baseline score of the first-round answer", l + pw / 2, H - 8);
  // dots
  const Y = SW.rows.test.y;
  for (const d of SW.dots) {
    ctx.beginPath(); ctx.arc(d.x, d.y, d.i === SW.hover ? R + 4 : R, 0, Math.PI * 2);
    ctx.fillStyle = Y[d.i][0] ? "#43d88a" : "#ff6b82";
    ctx.globalAlpha = d.tx >= xt - R ? 1 : .55; ctx.fill();
    if (d.i === SW.hover) { ctx.globalAlpha = 1; ctx.lineWidth = 3; ctx.strokeStyle = "#fff"; ctx.stroke(); }
  }
  ctx.globalAlpha = 1;
  // threshold line
  ctx.strokeStyle = "#ffc53d"; ctx.lineWidth = 4; ctx.setLineDash([12, 8]); ctx.beginPath(); ctx.moveTo(xt, t - 24); ctx.lineTo(xt, H - b + 22); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = "#ffc53d"; ctx.font = "700 24px 'IBM Plex Mono', monospace"; ctx.textAlign = xt > W - 260 ? "right" : "left";
  ctx.fillText(` answer if ≥ ${SW.tau.toFixed(2)} `, xt + (xt > W - 260 ? -6 : 6), t - 4);
}
function swarmStats() {
  if (!SW.rows) return;
  const sc = swarmScores(), y = SW.rows.test.y.map(r => r[0]), n = sc.length;
  let na = 0, ha = 0; sc.forEach((s, i) => { if (s >= SW.tau) { na++; ha += y[i]; } });
  const nb = n - na, hb = y.reduce((a, c) => a + c, 0) - ha;
  $("swTauV").textContent = SW.tau.toFixed(2);
  $("swAbove").textContent = na ? pct(ha / na, 0) : "–"; $("swAboveS").textContent = `accuracy of ${na} answers given`;
  $("swBelow").textContent = nb ? pct(hb / nb, 0) : "–"; $("swBelowS").textContent = `would be right among ${nb} held back`;
  const aP = auroc(SW.rows.test.p.map(r => r[0]), y), aH = auroc(SW.rows.test.hand.map(r => r[0]), y);
  countUp($("swAuc"), SW.mode === "p" ? aP : aH, 3);
  $("swAucS").textContent = SW.mode === "p" ? `baseline: ${aH.toFixed(3)}` : `G-ABRAG: ${aP.toFixed(3)}`;
}
function swarmHover(ev) {
  if (!SW.rows) return;
  const cv = $("swarm"), r = cv.getBoundingClientRect(), k = SWC.W / r.width;
  const mx = (ev.clientX - r.left) * k, my = (ev.clientY - r.top) * k;
  let best = -1, bd = (SWC.R * 2.2) ** 2;
  for (const d of SW.dots) { const dd = (d.x - mx) ** 2 + (d.y - my) ** 2; if (dd < bd) { bd = dd; best = d.i; } }
  if (best !== SW.hover) { SW.hover = best; swarmDraw(); }
  const tip = $("swTip");
  if (best < 0) { tip.style.opacity = 0; return; }
  const T = SW.rows.test, ok = T.y[best][0];
  tip.innerHTML = `<b>${esc(T.q[best])}</b><div class="k">first-round answer</div>${esc(T.ans[best][0])} <span style="color:${ok ? "#159a52" : "#d8364f"};font-weight:700">${ok ? "✓ right" : "✗ wrong"}</span>
    <div class="k">gold</div>${esc(T.gold[best])}<div class="k">scores</div>G-ABRAG p = ${fmt(T.p[best][0], 2)} · baseline = ${fmt(T.hand[best][0], 2)}`;
  const card = cv.parentElement.getBoundingClientRect();
  let x = ev.clientX - card.left + 14, y = ev.clientY - card.top + 14;
  if (x > card.width - 300) x = ev.clientX - card.left - 310;
  tip.style.left = Math.max(6, x) + "px"; tip.style.top = y + "px"; tip.style.opacity = 1;
}

/* =================================================================== problem charts */
function signalsChart() {
  const svg = $("chartSignals"); clear(svg);
  const groups = [["ext_hotpotqa_qwen", "Qwen", "Hotpot"], ["ext_triviaqa_qwen", "Qwen", "Trivia"], ["ext_hotpotqa_llama", "Llama", "Hotpot"],
    ["ext_triviaqa_llama", "Llama", "Trivia"], ["committed_hotpotqa_claude", "Claude", "Hotpot"], ["committed_triviaqa_claude", "Claude", "Trivia"]];
  const sigs = ["S1", "S2", "S2star", "g_lex", "g_nli"];
  const box = {l: 40, t: 10, w: 510, h: 226};
  const {sy} = axes(svg, box, 0, 1, 0.2, 0.9, [], [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], null, "AUROC", v => v, v => v.toFixed(1));
  el("line", {x1: box.l, x2: box.l + box.w, y1: sy(0.5), y2: sy(0.5), stroke: "var(--ink)", "stroke-dasharray": "5 4", "stroke-width": 1.5}, svg);
  txt(svg, box.l + box.w - 2, sy(0.5) - 5, "coin flip", {"text-anchor": "end"});
  const bw = box.w / groups.length;
  groups.forEach(([k, a, b2], gi) => {
    const v = DATA.signal_auroc[k]; if (!v) return;
    sigs.forEach((s, si) => {
      const w = (bw - 14) / sigs.length, x = box.l + gi * bw + 7 + si * w, y = sy(Math.max(v[s], 0.2));
      const r = el("rect", {x: x + 1, y, width: w - 2, height: box.t + box.h - y, fill: SIGCOL[s], rx: 2.5}, svg);
      el("title", {}, r).textContent = `${a} · ${b2}: ${SIGNAME[s]} = ${v[s].toFixed(3)}`;
      grow(r, "center bottom", 60 + gi * 80 + si * 25);
    });
    txt(svg, box.l + gi * bw + bw / 2, box.t + box.h + 17, a, {"text-anchor": "middle", class: "lbl"});
    txt(svg, box.l + gi * bw + bw / 2, box.t + box.h + 32, b2, {"text-anchor": "middle"});
  });
  $("legendSignals").innerHTML = sigs.map(s => `<span><i style="background:${SIGCOL[s]}"></i>${SIGNAME[s]}${s === "S2" ? " (baseline)" : s === "S2star" ? " (ours)" : ""}</span>`).join("");
}
function relChart(i) {
  const S = DATA.settings[i], svg = $("chartRel"); clear(svg);
  const box = {l: 44, t: 10, w: 500, h: 236};
  const {sx, sy} = axes(svg, box, 0, 1, 0, 1, [0, .2, .4, .6, .8, 1], [0, .2, .4, .6, .8, 1], "confidence", "accuracy", v => v.toFixed(1), v => v.toFixed(1));
  el("line", {x1: sx(0), y1: sy(0), x2: sx(1), y2: sy(1), stroke: "var(--muted)", "stroke-dasharray": "5 5"}, svg);
  txt(svg, sx(.78), sy(.84), "perfect calibration", {transform: `rotate(-25 ${sx(.78)} ${sy(.84)})`});
  for (const [k, col] of [["hand", "var(--b)"], ["gabrag", "var(--g)"]]) {
    const pts = S.reliability[k];
    const pl = el("polyline", {points: pts.map(p => `${sx(p.conf)},${sy(p.acc)}`).join(" "), fill: "none", stroke: col, "stroke-width": 3, "stroke-linejoin": "round"}, svg);
    if (!REDUCED) { const L = 1200; pl.style.strokeDasharray = L; pl.style.strokeDashoffset = L; requestAnimationFrame(() => { pl.style.transition = "stroke-dashoffset 1s"; pl.style.strokeDashoffset = 0; }); }
    pts.forEach(p => { const c = el("circle", {cx: sx(p.conf), cy: sy(p.acc), r: Math.min(8, 3 + Math.sqrt(p.n) / 6), fill: col}, svg); el("title", {}, c).textContent = `confidence ${p.conf.toFixed(2)} → accuracy ${p.acc.toFixed(2)} (n=${p.n})`; });
  }
  $("relEce").innerHTML = `ECE <b class="num" style="color:var(--b)">${fmt(S.ece_all.hand)}</b> → <b class="num" style="color:var(--g)">${fmt(S.ece_all.gabrag)}</b>`;
}

/* =================================================================== how it works */
const NODES = [
  {x: 16, y: 113, w: 118, t: "Question", s: "user asks", c: "var(--ink)", f: "var(--surface)", d: 0},
  {x: 160, y: 113, w: 150, t: "Retrieve", s: "BM25 + dense → rerank", c: "var(--sky)", f: "var(--sky-soft)", d: 0},
  {x: 336, y: 113, w: 140, t: "Evidence", s: "top K = 5 · 10 · 15", c: "var(--sky)", f: "var(--sky-soft)", d: 0},
  {x: 502, y: 113, w: 136, t: "LLM answer", s: "greedy decoding", c: "var(--v)", f: "var(--v-soft)", d: 0},
  {x: 676, y: 34, w: 176, t: "Ground", s: "g_lex · exact · g_nli", c: "var(--hl)", f: "var(--hl-soft)", d: 2},
  {x: 676, y: 192, w: 176, t: "Certainty & spread", s: "S₁ tokens · S₃ rerank", c: "var(--v)", f: "var(--v-soft)", d: 1},
  {x: 890, y: 113, w: 136, t: "Calibrate", s: "p(correct)", c: "var(--g)", f: "var(--g-soft)", d: 3},
  {x: 1052, y: 113, w: 114, t: "Decide", s: "stop · +5 · best", c: "var(--pink)", f: "var(--pink-soft)", d: 4},
];
const DETAIL = [
  {h: "Retrieve and answer", f: `pool  = rerank( RRF( BM25 top-20 ∪ dense top-20 ) )
round t:  evidence E_K = top K passages,  K = 5t
          answer  a   = LLM(question, E_K)`,
   p: ["A hybrid retriever ranks a pooled corpus once: BM25 and dense bge-large search, merged by reciprocal rank fusion and re-scored by a cross-encoder. Each round reads five more passages from that ranking, up to three rounds.",
       "The retriever and the generator are unchanged. Everything G-ABRAG adds happens after the answer is written."]},
  {h: "Certainty and spread", f: `S1 = mean token probability of a
S3 = variance of min-max normalised
     reranker scores of E_K`,
   p: ["Two cheap signals come for free with every round: how sure the model was about its own tokens, and how cleanly the reranker separated good passages from bad ones.",
       "Token certainty turns out to be the strongest single signal for the open models; on its own it is still badly calibrated."]},
  {h: "Ground the answer in the evidence", f: `ã     = normalise(answer)          |ã| tokens
g_lex = max over passages e,
            windows s of |ã|..|ã|+2 tokens
        token-F1(ã, s)
exact = 1 if ã occurs verbatim in some e
g_nli = max_e P(entail | e, "The answer to … is a")
S2*   = ½ g_lex + ½ g_nli`,
   p: ["An embedding of a two-word answer says little when compared with whole passages. G-ABRAG looks for the answer inside the evidence at its own scale, comparing every window of about the answer's length token by token.",
       "It takes about a millisecond and needs no model. The optional NLI check adds latency but no accuracy in our experiments, so the recommended setup is lexical-only."]},
  {h: "Calibrate", f: `x = [S1, S2*, S3, g_lex, g_nli, exact, K]
p(correct | x) = σ( b + Σ_j w_j · (x_j − μ_j) / σ_j )

fit on dev questions · L2 penalty · C by grouped CV
test questions are never seen while fitting`,
   p: ["A seven-feature logistic model turns the signals into the probability that the answer is exactly right. Seven weights and a bias: easy to read, quick to fit, and the language model is never trained.",
       "You can fit it yourself in the Train it section below."]},
  {h: "Decide", f: `if p(correct) ≥ τ  or  t = 3:   return answer
else:                            K ← K + 5 ;  t ← t + 1

best-answer mode:
    return the visited answer with the highest p`,
   p: ["The threshold now means something: stop once the answer is right with probability τ. It is chosen on dev at the same retrieval cost as the baseline, or for the best dev accuracy.",
       "Because p is comparable between rounds, G-ABRAG can also return the most trustworthy answer it has seen. Extra passages turn right answers into wrong ones about as often as the reverse, which is where the largest accuracy gains come from."]},
];
function pipeInit() {
  const svg = $("pipe"); clear(svg);
  const defs = el("defs", {}, svg);
  const mk = el("marker", {id: "arr", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse"}, defs);
  el("path", {d: "M0 0L10 5L0 10z", fill: "var(--muted)"}, mk);
  const mk2 = el("marker", {id: "arrg", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse"}, defs);
  el("path", {d: "M0 0L10 5L0 10z", fill: "var(--g)"}, mk2);
  const H = 64, cx = n => n.x + n.w / 2, cyy = n => n.y + H / 2, N = NODES;
  const edge = (a, b2) => el("path", {class: "edge", d: `M${a.x + a.w} ${cyy(a)} C ${a.x + a.w + 30} ${cyy(a)}, ${b2.x - 30} ${cyy(b2)}, ${b2.x - 4} ${cyy(b2)}`, "marker-end": "url(#arr)"}, svg);
  edge(N[0], N[1]); edge(N[1], N[2]); edge(N[2], N[3]); edge(N[3], N[4]); edge(N[3], N[5]); edge(N[4], N[6]); edge(N[5], N[6]); edge(N[6], N[7]);
  el("path", {class: "edge", d: `M${cx(N[2])} ${N[2].y} C ${cx(N[2])} 40, 600 22, ${N[4].x - 4} 52`, "stroke-dasharray": "3 4", "marker-end": "url(#arr)"}, svg);
  txt(svg, 520, 26, "evidence feeds the grounding test", {"text-anchor": "middle"});
  const loopD = `M${cx(N[7])} ${N[7].y + H} L${cx(N[7])} 276 L${cx(N[2])} 276 L${cx(N[2])} ${N[2].y + H + 4}`;
  el("path", {class: "loop", d: loopD, "marker-end": "url(#arrg)"}, svg);
  el("text", {class: "looplbl", x: (cx(N[7]) + cx(N[2])) / 2, y: 270, "text-anchor": "middle"}, svg).textContent = "p(correct) < τ  →  read 5 more passages";
  const nodes = N.map((n, i) => {
    const g = el("g", {class: "node", tabindex: 0, role: "button", "aria-label": n.t}, svg);
    el("rect", {x: n.x, y: n.y, width: n.w, height: H, rx: 14, style: `fill:${n.f};stroke:${n.c}`}, g);
    el("text", {x: cx(n), y: n.y + 28, "text-anchor": "middle"}, g).textContent = n.t;
    el("text", {class: "sub", x: cx(n), y: n.y + 47, "text-anchor": "middle"}, g).textContent = n.s;
    const pick = () => showDetail(n.d);
    g.addEventListener("click", pick); g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
    return g;
  });
  // travelling packets (the loop running twice: retrieve more once, then stop)
  const route = `M${cx(N[0])} ${cyy(N[0])} L${cx(N[1])} ${cyy(N[1])} L${cx(N[2])} ${cyy(N[2])} L${cx(N[3])} ${cyy(N[3])} L${cx(N[4])} ${cyy(N[4])} L${cx(N[6])} ${cyy(N[6])} L${cx(N[7])} ${cyy(N[7])} L${cx(N[7])} 276 L${cx(N[2])} 276 L${cx(N[2])} ${cyy(N[2])} L${cx(N[3])} ${cyy(N[3])} L${cx(N[5])} ${cyy(N[5])} L${cx(N[6])} ${cyy(N[6])} L${cx(N[7])} ${cyy(N[7])}`;
  if (!REDUCED) {
    [["var(--g)", "0s"], ["var(--hl)", "-4.5s"]].forEach(([c, begin]) => {
      const p = el("circle", {r: 8, class: "packet", fill: c, style: `fill:${c};color:${c}`}, svg);
      const am = el("animateMotion", {dur: "9s", repeatCount: "indefinite", path: route, begin}, p);
      am.setAttribute("calcMode", "linear");
    });
  }
  const showDetail = d => {
    nodes.forEach((g, i) => g.classList.toggle("sel", NODES[i].d === d));
    const D = DETAIL[d];
    $("mDetail").innerHTML = `<div class="formula" style="border-left-color:${["var(--sky)", "var(--v)", "var(--hl)", "var(--g)", "var(--pink)"][d]}">${esc(D.f)}</div><div><h3>${D.h}</h3>${D.p.map(p => `<p>${p}</p>`).join("")}</div>`;
  };
  pipeInit.show = showDetail;
  showDetail(2);
}

/* =================================================================== live demo */
const DM = {set: 0, filter: "all", q: 0, t: 0, timer: null};
const TAGS = {gabrag_wins: ["G-ABRAG right · baseline wrong", "w"], baseline_wins: ["Baseline right · G-ABRAG wrong", "l"], typical: ["Typical question", ""]};
function demoInit() {
  fillSelect($("setSel"), () => { DM.set = +$("setSel").value; DM.q = 0; DM.t = 0; renderList(); renderQ(); });
  document.querySelectorAll("#qFilters button").forEach(b => b.onclick = () => {
    DM.filter = b.dataset.f; document.querySelectorAll("#qFilters button").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    renderList(); const f = filtered(); if (f.length) { DM.q = f[0].i; DM.t = 0; renderList(); renderQ(); }
  });
  $("playBtn").onclick = () => DM.timer ? stopPlay() : play();
  $("toPlay").onclick = toPlayground;
  renderList(); renderQ();
}
function play() {
  DM.t = 0; renderRound(); $("playBtn").textContent = "■ Stop";
  DM.timer = setInterval(() => { if (DM.t >= 2) return stopPlay(); DM.t++; renderRound(); }, REDUCED ? 600 : 2000);
}
function stopPlay() { clearInterval(DM.timer); DM.timer = null; $("playBtn").textContent = "▶ Play rounds"; }
function filtered() { return DATA.settings[DM.set].demo.map((q, i) => ({q, i})).filter(x => DM.filter === "all" || x.q.tag === DM.filter); }
function renderList() {
  const list = $("qList"); list.innerHTML = "";
  filtered().forEach(({q, i}) => {
    const b = document.createElement("button"); b.className = "qitem"; b.type = "button"; b.setAttribute("role", "option"); b.id = `q${DM.set}_${i}`;
    b.setAttribute("aria-selected", String(i === DM.q));
    b.innerHTML = `<span class="tg ${TAGS[q.tag][1]}">${TAGS[q.tag][0]}</span>${esc(q.question)}`;
    b.onclick = () => { stopPlay(); DM.q = i; DM.t = 0; [...list.children].forEach(c => c.setAttribute("aria-selected", String(c === b))); renderQ(); };
    list.appendChild(b);
  });
}
function selectDemo(setIdx, qIdx) {
  DM.set = setIdx; $("setSel").value = setIdx; DM.filter = "all";
  document.querySelectorAll("#qFilters button").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.f === "all")));
  DM.q = qIdx; DM.t = 0; renderList(); renderQ();
}
function renderQ() {
  const S = DATA.settings[DM.set], q = S.demo[DM.q];
  $("qTag").textContent = TAGS[q.tag][0]; $("qText").textContent = q.question; $("qGold").textContent = q.gold; $("qId").textContent = "test id " + q.qid;
  const tl = $("tl"); tl.innerHTML = "";
  q.iters.forEach((it, t) => {
    if (t) { const ln = document.createElement("span"); ln.className = "tline"; tl.appendChild(ln); }
    const b = document.createElement("button"); b.className = "tnode"; b.type = "button"; b.setAttribute("role", "tab"); b.id = "tn" + t; b.dataset.t = t;
    b.innerHTML = `<span class="dot" style="background:${it.correct ? "var(--ok)" : "var(--no)"}"></span>Round ${t + 1} · K=${it.K}`;
    b.title = it.correct ? "answer at this round is right" : "answer at this round is wrong";
    b.onclick = () => { stopPlay(); DM.t = t; renderRound(); };
    tl.appendChild(b);
  });
  const pol = runPolicies(q, S);
  const rows = [["Hand-weighted baseline", pol.baseline, "var(--b)", `τ = ${S.tau.baseline}`],
                ["G-ABRAG · same cost", pol.gabrag, "var(--g)", `τ = ${S.tau.gabrag}`],
                ["G-ABRAG + best answer", pol.best, "var(--hl)", `τ = ${S.tau.gabrag_best}`]];
  $("outTable").innerHTML = `<thead><tr><th>Method</th><th>Rounds</th><th>Answer returned</th><th></th></tr></thead><tbody>` + rows.map(([n, p, c, tau]) => {
    const it = q.iters[p.pick];
    return `<tr><td><span class="swatch" style="background:${c}"></span><b>${n}</b><div class="note">${tau}</div></td><td class="num">${p.stop + 1}</td><td class="ans">${esc(it.answer.slice(0, 140))}${p.pick !== p.stop ? `<div class="note">picked from round ${p.pick + 1}</div>` : ""}</td><td>${it.correct ? '<span class="chip ok">✓ right</span>' : '<span class="chip no">✗ wrong</span>'}</td></tr>`;
  }).join("") + "</tbody>";
  renderRound();
}
function contributions(M, x) {           // push of each feature relative to an average dev answer
  let base = M.intercept_raw; for (const f of M.features) base += M.coef_raw[f] * M.mean[f];
  const parts = M.features.map(f => [f, M.coef_raw[f] * (x[f] - M.mean[f])]);
  return {base, parts, z: base + parts.reduce((a, [, c]) => a + c, 0)};
}
function waterfall(host, {base, parts, z}) {
  const maxAbs = Math.max(2, ...parts.map(([, c]) => Math.abs(c)));
  host.innerHTML = parts.filter(([f]) => f !== "K" || Math.abs(parts.find(p => p[0] === "K")[1]) > .01).map(([f, c]) => {
    const w = Math.abs(c) / maxAbs * 50;
    return `<div class="wf"><span class="note" style="color:${SIGCOL[f]};font-weight:600">${SIGNAME[f]}</span><span class="track"><span class="mid"></span><i style="left:${c >= 0 ? 50 : 50 - w}%;width:${w}%;background:${c >= 0 ? "var(--g)" : "var(--b)"}"></i></span><span class="v">${sgn(c, 2)}</span></div>`;
  }).join("") + `<div class="note" style="margin-top:6px">Typical answer p = ${sigmoid(base).toFixed(2)} → this answer p = <b>${sigmoid(z).toFixed(3)}</b>. Green pushes towards "right", orange away.</div>`;
}
function renderRound() {
  const S = DATA.settings[DM.set], q = S.demo[DM.q], t = DM.t, it = q.iters[t];
  document.querySelectorAll("#tl .tnode").forEach(b => b.setAttribute("aria-selected", String(+b.dataset.t === t)));
  $("ansText").textContent = it.answer || "(empty)";
  $("ansChips").innerHTML = (it.correct ? '<span class="chip ok">✓ exact match with gold</span>' : '<span class="chip no">✗ not an exact match</span>') + `<span class="chip more">token-F1 ${fmt(it.f1, 2)}</span>`;
  const bars = [["S1", it.S1, it.S1], ["S3", Math.min(1, it.S3 * 4), it.S3], ["g_lex", it.g_lex, it.g_lex], ["exact", it.exact, it.exact], ["g_nli", it.g_nli, it.g_nli], ["S2", it.S2, it.S2]];
  $("sigBars").innerHTML = bars.map(([k, w, v]) => `<div class="sig"><span class="nm">${SIGNAME[k]}${k === "S2" ? " · baseline only" : ""}</span><span class="bar"><i style="width:${clamp01(w) * 100}%;background:${SIGCOL[k]}"></i></span><span class="v">${k === "exact" ? (v ? "yes" : "no") : fmt(v, 2)}</span></div>`).join("");
  const pol = runPolicies(q, S);
  const verdict = (v, tau, pc) => t > pc.stop ? '<span class="chip more">stopped earlier</span>' : v >= tau ? '<span class="chip stop">STOP here</span>' : t === 2 ? '<span class="chip stop">budget used, stop</span>' : '<span class="chip more">read 5 more</span>';
  gauge($("gaugeB"), it.conf_hand, S.tau.baseline, "var(--b)"); $("gB").textContent = fmt(it.conf_hand, 2); $("gBv").innerHTML = verdict(it.conf_hand, S.tau.baseline, pol.baseline);
  gauge($("gaugeG"), it.p, S.tau.gabrag, "var(--g)"); $("gG").textContent = fmt(it.p, 2); $("gGv").innerHTML = verdict(it.p, S.tau.gabrag, pol.gabrag);
  $("gGsub").textContent = `stops at ${S.tau.gabrag} (dev-chosen, same cost)`;
  const M = S.model_full, x = {S1: it.S1, S2star: .5 * it.g_lex + .5 * it.g_nli, S3: it.S3, g_lex: it.g_lex, g_nli: it.g_nli, exact: it.exact, K: it.K};
  waterfall($("why"), contributions(M, x));
  const K = it.K, prevK = t ? q.iters[t - 1].K : 0, texts = q.passages.slice(0, K).map(p => p.text), g = gLex(it.answer, texts);
  const maxS = Math.max(...q.passages.map(p => p.score)), minS = Math.min(...q.passages.map(p => p.score));
  $("evHead").textContent = `Evidence · top ${K} reranked passages${g.value > 0 ? ` · grounding span found in [${g.pi + 1}] (F1 ${g.value.toFixed(2)})` : " · answer not found in the evidence"}`;
  $("evid").innerHTML = q.passages.slice(0, K).map((p, i) => {
    const isG = i === g.pi && g.value > 0, body = isG ? highlight(p.text, g.s, g.e) : esc(p.text);
    const w = maxS > minS ? (p.score - minS) / (maxS - minS) * 100 : 50;
    return `<div class="pas ${i >= prevK && t > 0 ? "new" : ""} ${isG ? "ground" : ""}" style="animation-delay:${(i - prevK) * 60}ms"><div class="ph"><span>[${i + 1}]${isG ? " · grounds the answer" : ""}</span><span>rerank ${p.score.toFixed(2)}<span class="rs"><i style="width:${w}%"></i></span></span></div>${body}</div>`;
  }).join("");
}
function toPlayground() {
  const S = DATA.settings[DM.set], q = S.demo[DM.q], it = q.iters[DM.t];
  $("pgQ").value = q.question; $("pgA").value = q.iters.map(x => x.answer.replace(/\n+/g, " ")).filter((v, i, a) => a.indexOf(v) === i).join("\n");
  $("pgE").value = q.passages.slice(0, it.K).map(p => p.text.replace(/\s*\n\s*/g, " ")).join("\n");
  $("pgS1").value = it.S1; $("pgS3").value = Math.min(.25, it.S3); $("pgK").value = String(it.K); $("pgM").value = String(DM.set);
  pgRun(); $("playground").scrollIntoView({behavior: REDUCED ? "auto" : "smooth"});
}

/* =================================================================== game */
const GM = {set: 0, list: [], r: 0, score: {you: 0, base: 0, gab: 0}, done: false, answered: false};
function gameInit() {
  fillSelect($("gSet"), () => { GM.set = +$("gSet").value; newGame(); });
  $("gYes").onclick = () => answerGame(1); $("gNo").onclick = () => answerGame(0);
  $("gNext").onclick = nextRound; $("gRestart").onclick = newGame;
  $("gHint").addEventListener("change", renderGameEv);
  newGame();
}
function newGame() {
  const S = DATA.settings[GM.set];
  const typ = S.demo.filter(q => q.tag === "typical"), rest = S.demo.filter(q => q.tag !== "typical");
  const shuffle = a => { const b = [...a]; for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; };
  GM.list = [...shuffle(typ), ...shuffle(rest)].slice(0, 8);
  GM.r = 0; GM.score = {you: 0, base: 0, gab: 0}; GM.done = false;
  renderGame(); renderBoard();
  $("gSummary").textContent = "Each correct call scores a point.";
}
function renderGame() {
  const q = GM.list[GM.r]; GM.answered = false;
  $("gRound").textContent = `Round ${GM.r + 1} of ${GM.list.length}`;
  $("gProg").innerHTML = GM.list.map((_, i) => `<i class="${i < GM.r ? "done" : i === GM.r ? "cur" : ""}"></i>`).join("");
  $("gQ").textContent = q.question; $("gA").textContent = q.iters[0].answer;
  $("gYes").disabled = $("gNo").disabled = false; $("gNext").disabled = true;
  $("gReveal").classList.remove("on"); $("gReveal").innerHTML = "";
  renderGameEv();
}
function renderGameEv() {
  const q = GM.list[GM.r]; if (!q) return;
  const texts = q.passages.slice(0, 5).map(p => p.text), g = $("gHint").checked ? gLex(q.iters[0].answer, texts) : {pi: -1, value: 0};
  $("gEv").innerHTML = texts.map((t, i) => `<div class="pas ${i === g.pi && g.value > 0 ? "ground" : ""}"><div class="ph"><span>[${i + 1}]</span></div>${i === g.pi && g.value > 0 ? highlight(t, g.s, g.e) : esc(t)}</div>`).join("");
}
function answerGame(you) {
  if (GM.answered) return; GM.answered = true;
  const q = GM.list[GM.r], it = q.iters[0], truth = it.correct;
  const base = it.conf_hand >= 0.6 ? 1 : 0, gab = it.p >= 0.5 ? 1 : 0;
  GM.score.you += +(you === truth); GM.score.base += +(base === truth); GM.score.gab += +(gab === truth);
  const row = (n, call, extra) => `<tr><td><b>${n}</b> <span class="note">${extra}</span></td><td>says ${call ? "right" : "wrong"}</td><td>${call === truth ? '<span class="chip ok">✓ point</span>' : '<span class="chip no">✗</span>'}</td></tr>`;
  $("gReveal").innerHTML = `<div>Gold answer: <b>${esc(q.gold)}</b> — the model's answer is ${truth ? '<span class="chip ok">exactly right</span>' : '<span class="chip no">wrong</span>'}</div>
    <table>${row("You", you, "")}${row("Baseline", base, `score ${fmt(it.conf_hand, 2)}`)}${row("G-ABRAG", gab, `p = ${fmt(it.p, 2)}`)}</table>`;
  $("gReveal").classList.add("on");
  $("gYes").disabled = $("gNo").disabled = true; $("gNext").disabled = false;
  $("gNext").textContent = GM.r + 1 >= GM.list.length ? "See final score" : "Next question →";
  renderBoard();
}
function nextRound() {
  if (GM.r + 1 >= GM.list.length) {
    GM.done = true; const s = GM.score, best = Math.max(s.you, s.base, s.gab);
    const who = [s.gab === best ? "G-ABRAG" : null, s.you === best ? "you" : null, s.base === best ? "the baseline" : null].filter(Boolean).join(" and ");
    $("gSummary").innerHTML = `<b>Final: you ${s.you}, baseline ${s.base}, G-ABRAG ${s.gab} out of ${GM.list.length}.</b> Top score: ${who}. Press New game for another eight questions.`;
    $("gProg").innerHTML = GM.list.map(() => `<i class="done"></i>`).join(""); $("gNext").disabled = true; return;
  }
  GM.r++; renderGame();
}
function renderBoard() {
  const n = GM.list.length, s = GM.score;
  $("gBoard").innerHTML = [["You", s.you, "var(--v)"], ["Baseline", s.base, "var(--b)"], ["G-ABRAG", s.gab, "var(--g)"]].map(([nm, v, c]) =>
    `<div class="bar3"><span class="n">${nm}</span><span class="t"><i style="width:${v / n * 100}%;background:${c}"></i></span><span class="v">${v}/${n}</span></div>`).join("");
}

/* =================================================================== training lab */
const LAB = {set: 0, feats: new Set(["S1", "S2star", "S3", "g_lex", "g_nli", "exact", "K"]), busy: false};
const PRESETS = {orig: ["S1", "S2", "S3"], gabrag: ["S1", "S2star", "S3", "g_lex", "g_nli", "exact", "K"], lex: ["S1", "S3", "g_lex", "exact", "K"], s1: ["S1"]};
function labInit() {
  fillSelect($("labSet"), () => { LAB.set = +$("labSet").value; labMetricsIdle(); });
  const host = $("labFeats");
  host.innerHTML = Object.keys(SIGNAME).map(f => `<button class="feat" type="button" data-f="${f}" aria-pressed="${LAB.feats.has(f)}" style="color:${SIGCOL[f]}"><i style="background:${SIGCOL[f]}"></i><span style="color:var(--ink)">${SIGNAME[f]}</span></button>`).join("");
  host.querySelectorAll(".feat").forEach(b => b.onclick = () => {
    const f = b.dataset.f; LAB.feats.has(f) ? LAB.feats.delete(f) : LAB.feats.add(f); b.setAttribute("aria-pressed", String(LAB.feats.has(f)));
  });
  document.querySelectorAll("#labPresets button").forEach(b => b.onclick = () => {
    LAB.feats = new Set(PRESETS[b.dataset.pre]);
    host.querySelectorAll(".feat").forEach(x => x.setAttribute("aria-pressed", String(LAB.feats.has(x.dataset.f))));
    const S = DATA.settings[LAB.set], C = b.dataset.pre === "orig" ? S.C_paper.learned_orig : b.dataset.pre === "lex" ? S.C_paper.gabrag_no_nli : S.C_paper.gabrag;
    $("labC").value = Math.log10(C); labCLabel();
  });
  $("labC").addEventListener("input", labCLabel); labCLabel();
  $("labTrain").onclick = () => labTrain();
  $("labCV").onclick = () => labCV();
  labMetricsIdle();
}
const labC = () => Math.pow(10, +$("labC").value);
function labCLabel() { const c = labC(); $("labCv").textContent = c < 1 ? c.toFixed(3) : c.toFixed(2); }
function labMetricsIdle() {
  $("labMetrics").innerHTML = ["Test AUROC (round 1)", "Calibration error", "EM at baseline's cost", "Retrieval rounds", "EM, free threshold", "Training"].map(l => `<div class="metric"><div class="l">${l}</div><div class="v num">–</div><div class="s">&nbsp;</div></div>`).join("");
}
function labData(R, split, feats) {
  const P = R[split], X = [], y = [], q = [];
  P.y.forEach((row, i) => row.forEach((yy, t) => { X.push(feats.map(f => P.F[f][i][t])); y.push(yy); q.push(i); }));
  return {X, y, q};
}
function solve(A, b) {                         // Gaussian elimination with partial pivoting
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const d = M[c][c] || 1e-12;
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / d; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / (M[r][r] || 1e-12); }
  return x;
}
/* L2 logistic regression on standardised features, intercept unpenalised (same objective as sklearn) */
function fitLR(X, y, C, onIter) {
  const n = X.length, d = X[0].length, mu = new Array(d).fill(0), sd = new Array(d).fill(0);
  X.forEach(r => r.forEach((v, j) => mu[j] += v / n)); X.forEach(r => r.forEach((v, j) => sd[j] += (v - mu[j]) ** 2 / n));
  for (let j = 0; j < d; j++) sd[j] = Math.sqrt(sd[j]) || 1;
  const Z = X.map(r => r.map((v, j) => (v - mu[j]) / sd[j]));
  let beta = new Array(d + 1).fill(0); const log = [];
  for (let it = 0; it < 40; it++) {
    const g = new Array(d + 1).fill(0), H = Array.from({length: d + 1}, () => new Array(d + 1).fill(0));
    let loss = 0;
    for (let i = 0; i < n; i++) {
      let z = beta[0]; for (let j = 0; j < d; j++) z += beta[j + 1] * Z[i][j];
      const p = sigmoid(z), w = p * (1 - p), r = p - y[i];
      loss += C * ((z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z))) - y[i] * z);
      const xi = [1, ...Z[i]];
      for (let a = 0; a <= d; a++) { g[a] += C * r * xi[a]; for (let b2 = a; b2 <= d; b2++) H[a][b2] += C * w * xi[a] * xi[b2]; }
    }
    for (let j = 1; j <= d; j++) { g[j] += beta[j]; H[j][j] += 1; loss += .5 * beta[j] ** 2; }
    for (let a = 0; a <= d; a++) for (let b2 = 0; b2 < a; b2++) H[a][b2] = H[b2][a];
    const step = solve(H, g); beta = beta.map((v, j) => v - step[j]);
    const sn = Math.sqrt(step.reduce((s, v) => s + v * v, 0));
    log.push({it: it + 1, loss, step: sn}); if (onIter) onIter(log[log.length - 1]);
    if (sn < 1e-8) break;
  }
  const predict = Xn => Xn.map(r => { let z = beta[0]; r.forEach((v, j) => z += beta[j + 1] * (v - mu[j]) / sd[j]); return sigmoid(z); });
  return {beta, mu, sd, log, predict};
}
function loopEval(conf, Y, tau, T = 3) {         // conf, Y: [question][round]
  let em = 0, it = 0;
  conf.forEach((row, i) => { const s = stopIndex(row, tau); em += Y[i][s]; it += s + 1; });
  return {EM: em / conf.length, iters: it / conf.length};
}
function chooseTau(conf, Y, maxIt) {
  let best = null;
  for (let k = 0; k <= 100; k++) {
    const tau = k / 100, r = loopEval(conf, Y, tau);
    if (maxIt !== null && r.iters > maxIt + 1e-12) continue;
    if (!best || r.EM > best.EM + 1e-12 || (Math.abs(r.EM - best.EM) < 1e-12 && r.iters < best.iters)) best = {tau, ...r};
  }
  return best;
}
const reshape = (flat, nq) => Array.from({length: nq}, (_, i) => flat.slice(3 * i, 3 * i + 3));
async function labTrain(Cforced) {
  if (LAB.busy) return; LAB.busy = true; $("labTrain").disabled = $("labCV").disabled = true;
  const feats = Object.keys(SIGNAME).filter(f => LAB.feats.has(f));
  const log = $("labLog");
  try {
    if (!feats.length) { log.textContent = "Select at least one signal."; return; }
    const S = DATA.settings[LAB.set]; log.textContent = `Loading ${S.label} …`;
    const R = await loadRows(S.key);
    const C = Cforced ?? labC(), dev = labData(R, "dev", feats), test = labData(R, "test", feats);
    log.textContent = `Fitting on ${dev.X.length} dev rounds (${R.dev.y.length} questions), ${feats.length} signals, C = ${C.toPrecision(3)}\n`;
    const t0 = performance.now(); const lines = [];
    const m = fitLR(dev.X, dev.y, C, l => lines.push(`iter ${String(l.it).padStart(2)}   loss ${l.loss.toFixed(4)}   |step| ${l.step.toExponential(2)}`));
    const ms = performance.now() - t0;
    for (const l of lines) { log.textContent += l + "\n"; log.scrollTop = log.scrollHeight; await sleep(110); }
    log.textContent += `converged in ${m.log.length} Newton steps, ${ms.toFixed(0)} ms\n`;
    // evaluate on test
    const pt = m.predict(test.X), nq = R.test.y.length;
    const P = reshape(pt, nq), Y = R.test.y, y0 = Y.map(r => r[0]), p0 = P.map(r => r[0]);
    const auc = auroc(p0, y0), aucB = auroc(R.test.hand.map(r => r[0]), y0);
    const ec = eceOf(p0, y0), ecB = eceOf(R.test.hand.map(r => r[0]), y0);
    const relAll = eceOf(pt, test.y);
    // threshold on dev (in-sample here), then the loop on test
    const pd = reshape(m.predict(dev.X), R.dev.y.length);
    const baseDev = loopEval(R.dev.hand, R.dev.y, 0.6), baseTest = loopEval(R.test.hand, Y, 0.6);
    const tIso = chooseTau(pd, R.dev.y, baseDev.iters), tFree = chooseTau(pd, R.dev.y, null);
    const iso = loopEval(P, Y, tIso.tau), free = loopEval(P, Y, tFree.tau);
    const cards = [
      ["Test AUROC (round 1)", auc, 3, "", `baseline ${aucB.toFixed(3)}`, auc >= aucB ? "var(--g)" : "var(--b)"],
      ["Calibration error", ec.ece, 3, "", `baseline ${ecB.ece.toFixed(3)} · lower is better`, ec.ece <= ecB.ece ? "var(--g)" : "var(--b)"],
      ["EM at baseline's cost", 100 * iso.EM, 1, "", `baseline ${(100 * baseTest.EM).toFixed(1)} · τ = ${tIso.tau.toFixed(2)}`, iso.EM >= baseTest.EM ? "var(--g)" : "var(--b)"],
      ["Retrieval rounds", iso.iters, 2, "", `baseline ${baseTest.iters.toFixed(2)}`, "var(--sky)"],
      ["EM, free threshold", 100 * free.EM, 1, "", `${free.iters.toFixed(2)} rounds · τ = ${tFree.tau.toFixed(2)}`, "var(--v)"],
      ["Training", m.log.length, 0, " steps", `${ms.toFixed(0)} ms in your browser`, "var(--pink)"],
    ];
    $("labMetrics").innerHTML = cards.map(([l, , , , s, c], i) => `<div class="metric"><div class="l">${l}</div><div class="v num" id="lm${i}" style="color:${c}">0</div><div class="s">${s}</div></div>`).join("");
    cards.forEach(([, v, dec, suf], i) => countUp($("lm" + i), v, dec, "", suf));
    labWeights(feats, m); labRel(relAll.bins, eceOf(R.test.hand.flat(), test.y).bins);
    const paper = S.ablation;
    const isG = feats.join() === PRESETS.gabrag.join(), isO = feats.join() === PRESETS.orig.join();
    $("labNote").innerHTML = `Trained on ${R.dev.y.length} dev questions, scored on ${nq} test questions of ${esc(S.label)}. ` +
      (isG ? `The paper's Python run of the same model reports test AUROC ${paper.gabrag.AUROC.toFixed(3)} and ECE ${paper.gabrag.ECE.toFixed(3)}. ` : "") +
      (isO ? `The paper's Python run of this model reports AUROC ${paper.learned_orig.AUROC.toFixed(3)} and ECE ${paper.learned_orig.ECE.toFixed(3)}. ` : "") +
      "Here the threshold is picked on in-sample dev predictions for speed; the paper uses cross-fitted dev predictions, so loop numbers can differ slightly.";
  } catch (e) { log.textContent += "\nError: " + e.message; console.error(e); }
  finally { LAB.busy = false; $("labTrain").disabled = $("labCV").disabled = false; }
}
function labWeights(feats, m) {
  const svg = $("labW"); clear(svg);
  const w = m.beta.slice(1), mx = Math.max(.5, ...w.map(Math.abs)), box = {l: 104, t: 6, w: 200, h: 200};
  const bh = Math.min(26, box.h / feats.length), cx = box.l + box.w / 2;
  el("line", {x1: cx, x2: cx, y1: box.t, y2: box.t + bh * feats.length, stroke: "var(--muted)"}, svg);
  feats.forEach((f, i) => {
    const y = box.t + i * bh + 3, len = Math.abs(w[i]) / mx * box.w / 2;
    const r = el("rect", {x: w[i] >= 0 ? cx : cx - len, y, width: Math.max(1, len), height: bh - 7, rx: 3, fill: SIGCOL[f]}, svg);
    grow(r, w[i] >= 0 ? "left center" : "right center", i * 50);
    txt(svg, box.l - 8, y + (bh - 7) / 2 + 4, SIGNAME[f], {"text-anchor": "end", class: "lbl", style: "font-size:11px"});
    txt(svg, w[i] >= 0 ? cx + len + 4 : cx - len - 4, y + (bh - 7) / 2 + 4, sgn(w[i], 2), {"text-anchor": w[i] >= 0 ? "start" : "end"});
  });
}
function labRel(bins, binsB) {
  const svg = $("labRel"); clear(svg);
  const box = {l: 36, t: 6, w: 270, h: 170};
  const {sx, sy} = axes(svg, box, 0, 1, 0, 1, [0, .5, 1], [0, .5, 1], "confidence", null, v => v, v => v);
  el("line", {x1: sx(0), y1: sy(0), x2: sx(1), y2: sy(1), stroke: "var(--muted)", "stroke-dasharray": "4 4"}, svg);
  for (const [B, c] of [[binsB, "var(--b)"], [bins, "var(--g)"]]) {
    el("polyline", {points: B.map(p => `${sx(p.conf)},${sy(p.acc)}`).join(" "), fill: "none", stroke: c, "stroke-width": 2.5}, svg);
    B.forEach(p => el("circle", {cx: sx(p.conf), cy: sy(p.acc), r: 3.5, fill: c}, svg));
  }
  txt(svg, box.l + 4, box.t + 12, "● your model", {style: "fill:var(--g)"}); txt(svg, box.l + 4, box.t + 26, "● baseline", {style: "fill:var(--b)"});
}
async function labCV() {
  if (LAB.busy) return;
  const feats = Object.keys(SIGNAME).filter(f => LAB.feats.has(f)); if (!feats.length) return;
  LAB.busy = true; $("labTrain").disabled = $("labCV").disabled = true;
  const log = $("labLog");
  try {
    const S = DATA.settings[LAB.set], R = await loadRows(S.key), dev = labData(R, "dev", feats), nq = R.dev.y.length;
    // seeded question-grouped folds
    let seed = 42; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
    const order = Array.from({length: nq}, (_, i) => i).sort(() => rnd() - .5), fold = new Array(nq);
    order.forEach((q, k) => fold[q] = k % 5);
    log.textContent = `5-fold cross-validation, grouped by question (${nq} dev questions)\n`;
    let best = null;
    for (const C of [0.01, 0.03, 0.1, 0.3, 1, 3, 10]) {
      let ll = 0, cnt = 0;
      for (let k = 0; k < 5; k++) {
        const tr = dev.X.map((x, i) => i).filter(i => fold[dev.q[i]] !== k), te = dev.X.map((x, i) => i).filter(i => fold[dev.q[i]] === k);
        const m = fitLR(tr.map(i => dev.X[i]), tr.map(i => dev.y[i]), C);
        const p = m.predict(te.map(i => dev.X[i]));
        te.forEach((i, j) => { const pp = Math.min(1 - 1e-6, Math.max(1e-6, p[j])); ll -= dev.y[i] * Math.log(pp) + (1 - dev.y[i]) * Math.log(1 - pp); cnt++; });
      }
      ll /= cnt; log.textContent += `C = ${String(C).padEnd(5)}  held-out log-loss ${ll.toFixed(4)}\n`; log.scrollTop = log.scrollHeight;
      if (!best || ll < best.ll) best = {C, ll};
      await sleep(90);
    }
    log.textContent += `→ best C = ${best.C}\n`;
    $("labC").value = Math.log10(best.C); labCLabel();
  } catch (e) { log.textContent += "\nError: " + e.message; }
  finally { LAB.busy = false; $("labTrain").disabled = $("labCV").disabled = false; }
}

/* =================================================================== playground */
const EXAMPLES = [
  {n: "Grounded answer", q: "In what year was the film Kiss and Tell released?", a: "1945\n1946", s1: 0.92,
   e: "Kiss and Tell is a 1945 American comedy film starring Shirley Temple as Corliss Archer.\nShirley Temple Black was an American actress, singer, dancer and diplomat. She served as Chief of Protocol of the United States from 1976 to 1977."},
  {n: "Verbose answer", q: "Which singer played the Goblin King Jareth in the film Labyrinth?", a: "David Bowie played the Goblin King Jareth in the film 'Labyrinth'.\nDavid Bowie\nJim Henson", s1: 0.93,
   e: "Labyrinth is a 1986 musical fantasy film directed by Jim Henson. It stars David Bowie as Jareth, the Goblin King, and Jennifer Connelly as Sarah.\nThe film was produced by George Lucas and written by Terry Jones."},
  {n: "Not in the evidence", q: "What government position was held by Shirley Temple?", a: "Secretary of Agriculture\nChief of Protocol", s1: 0.85,
   e: "Shirley Temple Black was an American actress, singer, dancer and diplomat. She served as Chief of Protocol of the United States from 1976 to 1977.\nKiss and Tell is a 1945 American comedy film starring Shirley Temple as Corliss Archer."},
  {n: "Abstention", q: "Who founded the Peabody Hotel?", a: "Unknown\nPeabody Ducks", s1: 0.55,
   e: "The Peabody Memphis is a luxury hotel in downtown Memphis, Tennessee. The hotel is known for the Peabody Ducks that live on the hotel rooftop."},
];
function playgroundInit() {
  $("pgExamples").innerHTML = EXAMPLES.map((x, i) => `<button class="btn small" type="button" data-i="${i}">${x.n}</button>`).join("");
  $("pgExamples").querySelectorAll(".btn").forEach(b => b.onclick = () => loadEx(+b.dataset.i));
  fillSelect($("pgM"));
  ["pgQ", "pgA", "pgE", "pgS1", "pgS3", "pgK", "pgM"].forEach(id => $(id).addEventListener("input", pgRun));
  loadEx(1);
}
function loadEx(i) { const x = EXAMPLES[i]; $("pgQ").value = x.q; $("pgA").value = x.a; $("pgE").value = x.e; $("pgS1").value = x.s1; pgRun(); }
function pgScore(M, answer, passages, base) {
  const g = gLex(answer, passages), x = {...base, g_lex: g.value, exact: g.exact ? 1 : 0};
  const c = contributions(M, x); return {g, x, c, p: sigmoid(c.z)};
}
function pgRun() {
  const S = DATA.settings[+$("pgM").value], M = S.model_nonli;
  const passages = $("pgE").value.split(/\n+/).map(s => s.trim()).filter(Boolean);
  const answers = $("pgA").value.split(/\n+/).map(s => s.trim()).filter(Boolean).slice(0, 6);
  const base = {S1: +$("pgS1").value, S3: +$("pgS3").value, K: +$("pgK").value};
  $("pgS1v").textContent = base.S1.toFixed(2); $("pgS3v").textContent = base.S3.toFixed(3);
  if (!answers.length) { $("pgP").textContent = "–"; return; }
  const r = pgScore(M, answers[0], passages, base), tau = M.tau_iso;
  $("pgP").textContent = r.p.toFixed(2); gauge($("pgGauge"), r.p, tau, "var(--g)");
  $("pgV").innerHTML = r.p >= tau ? `<span class="chip stop">STOP and answer</span> <span class="note">p ≥ τ = ${tau}</span>` : `<span class="chip more">read 5 more passages</span> <span class="note">p &lt; τ = ${tau}</span>`;
  $("pgGl").textContent = r.g.value.toFixed(2); $("pgEx").textContent = r.g.exact ? "yes" : "no";
  waterfall($("pgContrib"), r.c);
  $("pgEv").innerHTML = r.g.pi >= 0 ? passages.map((t, i) => i === r.g.pi ? highlight(t, r.g.s, r.g.e) : esc(t)).join("<br><br>") : esc(passages.join("\n\n")) + `<div class="note" style="margin-top:6px">No word of the answer occurs in the evidence.</div>`;
  const ranked = answers.map(a => ({a, ...pgScore(M, a, passages, base)})).sort((x, y) => y.p - x.p);
  $("pgArena").innerHTML = ranked.map((x, i) => `<div class="arena-row ${i === 0 ? "top" : ""}"><span class="rk">${i + 1}</span><span class="a">${esc(x.a)}${i === 0 && ranked.length > 1 ? ' <span class="chip g">returned</span>' : ""}</span><span class="t"><i style="width:${x.p * 100}%"></i></span><span class="num">${x.p.toFixed(2)}</span></div>`).join("") +
    `<div class="note" style="margin-top:6px">All candidates share the same S₁, S₃ and K here; in the real loop each round has its own.</div>`;
}

/* =================================================================== results */
const MNAMES = {static_k5: "Static, K=5", static_k10: "Static, K=10", static_k15: "Static, K=15", abrag: "Hand-weighted baseline (τ=0.6)",
  abrag_tuned: "Baseline, τ tuned on dev", gabrag: "G-ABRAG, same cost", gabrag_free: "G-ABRAG, τ tuned on dev", gabrag_free_best: "G-ABRAG + best answer"};
let RES = 0;
function results(i) {
  RES = i; const S = DATA.settings[i], st = S.stats, cs = S.conf_stats, bb = st.gabrag_free_best_vs_abrag;
  const sig = p => p < 0.05 ? "significant" : "not significant";
  $("resKpis").innerHTML = `
    <div class="ktile"><div class="l">Confidence AUROC · round 1</div><div class="v num"><span style="color:var(--b)">${S.ablation.hand.AUROC.toFixed(3)}</span> → <span style="color:var(--g)" id="k1">0</span></div><div class="s">${sgn(cs.dAUROC, 3)}, 95% CI [${cs.ci[0].toFixed(3)}, ${cs.ci[1].toFixed(3)}], ${cs.p < 0.001 ? "p < 0.001" : "p = " + cs.p.toFixed(3)}</div></div>
    <div class="ktile"><div class="l">Calibration error (ECE)</div><div class="v num"><span style="color:var(--b)">${S.ablation.hand.ECE.toFixed(3)}</span> → <span style="color:var(--g)" id="k2">0</span></div><div class="s">lower is better · round-1 answers</div></div>
    <div class="ktile"><div class="l">Best-answer EM vs baseline</div><div class="v num" id="k3" style="color:var(--pink)">0</div><div class="s">95% CI [${bb.ci[0].toFixed(1)}, ${bb.ci[1].toFixed(1)}] · McNemar p = ${bb.p.toFixed(3)} (${sig(bb.p)}) · ${sgn(bb.dIt, 2)} rounds</div></div>`;
  countUp($("k1"), S.ablation.gabrag.AUROC, 3); countUp($("k2"), S.ablation.gabrag.ECE, 3); countUp($("k3"), bb.dEM, 1, bb.dEM >= 0 ? "+" : "", " EM");
  const order = ["static_k5", "static_k10", "static_k15", "abrag", "abrag_tuned", "gabrag", "gabrag_free", "gabrag_free_best"];
  $("resTable").innerHTML = `<thead><tr><th>Method</th><th>τ</th><th>Exact match</th><th>F1</th><th>Rounds</th><th>AUROC</th><th>ECE</th></tr></thead><tbody>` +
    order.map(k => { const m = S.methods[k]; return `<tr class="${k.startsWith("gabrag") ? "us" : ""}"><td>${MNAMES[k]}</td><td class="num">${m.tau ?? "–"}</td><td class="num">${m.EM.toFixed(1)}${m.EM_ci ? `<span class="ci">[${m.EM_ci[0].toFixed(1)}, ${m.EM_ci[1].toFixed(1)}]</span>` : ""}</td><td class="num">${m.F1.toFixed(1)}</td><td class="num">${m.avg_iters.toFixed(2)}</td><td class="num">${m.AUROC.toFixed(3)}</td><td class="num">${m.ECE.toFixed(3)}</td></tr>`; }).join("") + "</tbody>";
  const iso = st.gabrag_vs_abrag;
  $("resFoot").textContent = `${S.label}, ${S.n_test} test questions. At exactly the same retrieval cost, G-ABRAG vs the baseline: ${sgn(iso.dEM)} EM, 95% CI [${iso.ci[0].toFixed(1)}, ${iso.ci[1].toFixed(1)}], McNemar p = ${iso.p.toFixed(3)} (${sig(iso.p)}). Brackets after EM are bootstrap 95% confidence intervals.`;
  sweepChart(); ablChart();
}
function sweepChart() {
  const S = DATA.settings[RES], svg = $("chartSweep"); clear(svg);
  const all = [...S.sweep.hand, ...S.sweep.gabrag, ...S.sweep_best, ...Object.values(S.static)];
  const lo = Math.floor(Math.min(...all.map(p => p.EM)) - 1), hi = Math.ceil(Math.max(...all.map(p => p.EM)) + 1);
  const box = {l: 44, t: 12, w: 500, h: 250}, yt = [], st = Math.max(1, Math.round((hi - lo) / 5));
  for (let v = lo; v <= hi; v += st) yt.push(v);
  const {sx, sy} = axes(svg, box, 1, 3, lo, hi, [1, 1.5, 2, 2.5, 3], yt, "average retrieval rounds", "exact match %");
  const line = (pts, col, w) => { const u = [...pts].sort((a, b) => a.it - b.it || a.tau - b.tau); el("polyline", {points: u.map(p => `${sx(p.it)},${sy(p.EM)}`).join(" "), fill: "none", stroke: col, "stroke-width": w, "stroke-linejoin": "round"}, svg); };
  line(S.sweep.hand, "var(--b)", 2.5); line(S.sweep.gabrag, "var(--g)", 2.5); line(S.sweep_best, "var(--hl)", 2.5);
  for (const [k, v] of Object.entries(S.static)) { const x = sx(v.it), y = sy(v.EM); el("rect", {x: x - 6, y: y - 6, width: 12, height: 12, transform: `rotate(45 ${x} ${y})`, fill: "var(--ink)"}, svg); txt(svg, x + (v.it > 2.5 ? -12 : 12), y + 4, k.replace("static_k", "K="), {"text-anchor": v.it > 2.5 ? "end" : "start"}); }
  const tau = +$("tauSl").value; $("tauV").textContent = tau.toFixed(2);
  const at = arr => arr.reduce((b, p) => Math.abs(p.tau - tau) < Math.abs(b.tau - tau) ? p : b, arr[0]);
  const pts = [[at(S.sweep.hand), "var(--b)"], [at(S.sweep.gabrag), "var(--g)"], [at(S.sweep_best), "var(--hl)"]];
  pts.forEach(([p, c]) => { el("circle", {cx: sx(p.it), cy: sy(p.EM), r: 11, fill: c, style: "opacity:.25"}, svg); el("circle", {cx: sx(p.it), cy: sy(p.EM), r: 6.5, fill: "var(--surface)", stroke: c, "stroke-width": 3.5}, svg); });
  $("sweepNote").innerHTML = `At τ = ${tau.toFixed(2)}: baseline <b class="num" style="color:var(--b)">${pts[0][0].EM.toFixed(1)}</b> EM at ${pts[0][0].it.toFixed(2)} rounds · G-ABRAG <b class="num" style="color:var(--g)">${pts[1][0].EM.toFixed(1)}</b> at ${pts[1][0].it.toFixed(2)} · best answer <b class="num" style="color:#b67600">${pts[2][0].EM.toFixed(1)}</b> at ${pts[2][0].it.toFixed(2)}. The baseline score is not a probability, so the same τ means something different for it.`;
}
$("tauSl").addEventListener("input", () => DATA && sweepChart());
function ablChart() {
  const S = DATA.settings[RES], svg = $("chartAbl"); clear(svg);
  const rows = [["hand", "Hand-weighted baseline", "var(--b)"], ["hand_s2star_rebal", "Hand weights + S₂*", "var(--muted)"], ["learned_orig", "Learned weights, old signals", "var(--sky)"],
    ["gabrag", "G-ABRAG (full)", "var(--g)"], ["gabrag_no_nli", "G-ABRAG without NLI", "var(--g)"], ["gabrag_no_lex", "… without lexical grounding", "var(--hl)"], ["gabrag_no_S1", "… without token certainty", "var(--v)"]];
  const vals = rows.map(([k]) => S.ablation[k].AUROC);
  const lo = Math.floor((Math.min(...vals) - 0.03) * 20) / 20, hi = Math.ceil((Math.max(...vals) + 0.01) * 20) / 20;
  const box = {l: 196, t: 6, w: 330, h: 272}, sx = v => box.l + (v - lo) / (hi - lo) * box.w, bh = box.h / rows.length;
  for (let v = lo; v <= hi + 1e-9; v += 0.05) { el("line", {x1: sx(v), x2: sx(v), y1: box.t, y2: box.t + box.h, stroke: "var(--line)"}, svg); txt(svg, sx(v), box.t + box.h + 18, v.toFixed(2), {"text-anchor": "middle"}); }
  rows.forEach(([k, n, c], i) => {
    const y = box.t + i * bh + 6, v = S.ablation[k].AUROC;
    const r = el("rect", {x: box.l, y, width: Math.max(2, sx(v) - box.l), height: bh - 12, fill: c, rx: 5}, svg);
    grow(r, "left center", i * 60);
    txt(svg, box.l - 10, y + (bh - 12) / 2 + 4, n, {"text-anchor": "end", class: "lbl"});
    txt(svg, sx(v) + 6, y + (bh - 12) / 2 + 4, v.toFixed(3));
  });
  txt(svg, box.l + box.w / 2, box.t + box.h + 36, "AUROC on first-round test answers", {"text-anchor": "middle"});
}
function publicChart() {
  const svg = $("chartPublic"); clear(svg); const P = DATA.public_traces;
  const g = [["committed_hotpotqa_claude", "Claude · HotpotQA"], ["committed_triviaqa_claude", "Claude · TriviaQA"], ["committed_hotpotqa_local", "Qwen · HotpotQA"], ["committed_hotpotqa_ollama", "Llama/Ollama · HotpotQA"]];
  const box = {l: 40, t: 8, w: 510, h: 160};
  const {sy} = axes(svg, box, 0, 1, 0.5, 0.9, [], [0.5, 0.6, 0.7, 0.8, 0.9], null, "AUROC", v => v, v => v.toFixed(1));
  const bw = box.w / g.length;
  g.forEach(([k, lab], i) => {
    const v = P[k]; if (!v) return;
    [["hand", "var(--b)"], ["gabrag", "var(--g)"]].forEach(([m, c], j) => {
      const x = box.l + i * bw + bw / 2 - 34 + j * 36, y = sy(Math.max(.5, v[m]));
      el("rect", {x, y, width: 32, height: box.t + box.h - y, rx: 4, fill: c}, svg);
      txt(svg, x + 16, y - 5, v[m].toFixed(2), {"text-anchor": "middle", class: "lbl", style: "font-size:11px"});
    });
    txt(svg, box.l + i * bw + bw / 2, box.t + box.h + 18, lab, {"text-anchor": "middle"});
  });
  txt(svg, box.l + box.w, box.t + box.h + 40, "orange = hand-weighted score · green = G-ABRAG (cross-fitted)", {"text-anchor": "end"});
}

/* =================================================================== help-desk chat */
const CH = {set: 0, used: new Set(), stats: {ans: 0, esc: 0, right: 0}, busy: false};
function chatInit() {
  fillSelect($("chatSet"), () => { CH.set = +$("chatSet").value; CH.used.clear(); chatReset(); chatSettings(); costRender(); });
  $("chatT").addEventListener("input", chatSettings);
  chatSettings(); chatReset();
}
function chatThreshold() {
  const S = DATA.settings[CH.set], T = +$("chatT").value;
  return {T, g: coverageAt(S.k5.p, S.k5.y, T), b: coverageAt(S.k5.hand, S.k5.y, T)};
}
function chatSettings() {
  const {T, g, b} = chatThreshold(), S = DATA.settings[CH.set];
  $("chatTv").textContent = Math.round(T * 100) + "%";
  $("chatThr").textContent = g.thr === null ? "–" : "p ≥ " + g.thr.toFixed(2);
  $("chatCov").textContent = pct(g.cov, 0); $("chatCovB").textContent = `baseline score: ${pct(b.cov, 0)}`;
  const svg = $("chartSim"); clear(svg);
  const box = {l: 40, t: 8, w: 344, h: 168};
  const {sx, sy} = axes(svg, box, 0.5, 0.95, 0, 1, [.5, .6, .7, .8, .9], [0, .25, .5, .75, 1], "target accuracy", null, v => Math.round(v * 100) + "%", v => Math.round(v * 100) + "%");
  const ts = []; for (let v = .5; v <= .951; v += .01) ts.push(+v.toFixed(2));
  for (const [arr, c] of [[S.k5.hand, "var(--b)"], [S.k5.p, "var(--g)"]]) {
    const pts = ts.map(v => [sx(v), sy(coverageAt(arr, S.k5.y, v).cov)]);
    el("path", {d: `M${pts[0][0]} ${sy(0)} ` + pts.map(p => `L${p[0]} ${p[1]}`).join(" ") + ` L${pts[pts.length - 1][0]} ${sy(0)} Z`, fill: c, style: `fill:${c};opacity:.12`}, svg);
    el("polyline", {points: pts.map(p => p.join(",")).join(" "), fill: "none", stroke: c, "stroke-width": 2.5}, svg);
  }
  el("line", {x1: sx(T), x2: sx(T), y1: box.t, y2: box.t + box.h, stroke: "var(--ink)", "stroke-dasharray": "3 4"}, svg);
  el("circle", {cx: sx(T), cy: sy(g.cov), r: 6, fill: "var(--g)"}, svg); el("circle", {cx: sx(T), cy: sy(b.cov), r: 6, fill: "var(--b)"}, svg);
}
function addMsg(cls, html) { const m = document.createElement("div"); m.className = "msg " + cls; m.innerHTML = html; $("msgs").appendChild(m); $("msgs").scrollTop = $("msgs").scrollHeight; return m; }
function chatReset() {
  $("msgs").innerHTML = ""; CH.stats = {ans: 0, esc: 0, right: 0};
  const S = DATA.settings[CH.set];
  addMsg("a", `Hi! I answer questions from the ${S.dataset === "hotpotqa" ? "HotpotQA Wikipedia" : "TriviaQA Wikipedia"} documents using ${esc(S.label.split(" · ")[0])}. I only answer when G-ABRAG says my answer is grounded and likely right; otherwise I hand you to a person. Tap a question below.`);
  chatSugg(); chatStatus();
}
function chatStatus() { const s = CH.stats; $("chatStatus").textContent = `G-ABRAG · answered ${s.ans} (${s.right} right) · handed over ${s.esc}`; }
function chatSugg() {
  const S = DATA.settings[CH.set], host = $("sugg"); host.innerHTML = "";
  const order = [...S.demo.keys()].filter(i => !CH.used.has(i));
  order.slice(0, 10).forEach(i => {
    const b = document.createElement("button"); b.type = "button"; b.textContent = S.demo[i].question; b.title = S.demo[i].question;
    b.onclick = () => ask(i); host.appendChild(b);
  });
  if (!order.length) host.innerHTML = '<span class="note">All sample questions asked. Change the knowledge base to continue.</span>';
}
async function ask(i) {
  if (CH.busy) return; CH.busy = true; CH.used.add(i); chatSugg();
  const S = DATA.settings[CH.set], q = S.demo[i], show = $("chatShow").checked, {g: thr} = chatThreshold();
  addMsg("u", esc(q.question));
  const typing = addMsg("a", '<span class="typing"><i></i><i></i><i></i></span>');
  await sleep(700);
  const pol = runPolicies(q, S).best;
  for (let t = 0; t <= pol.stop; t++) {
    const it = q.iters[t];
    if (show) {
      typing.remove();
      addMsg("sys", `round ${t + 1} · read top ${it.K} passages · draft “${esc(it.answer.slice(0, 50))}” · p(correct) = ${it.p.toFixed(2)}${t < pol.stop ? " → not sure, reading 5 more" : " → stop"}`);
      $("msgs").appendChild(typing);
    }
    await sleep(show ? 900 : 300);
  }
  typing.remove();
  const it = q.iters[pol.pick], cut = thr.thr ?? 1;
  const texts = q.passages.slice(0, it.K).map(p => p.text), gl = gLex(it.answer, texts);
  if (it.p >= cut) {
    const src = gl.pi >= 0 ? texts[gl.pi] : "", a = Math.max(0, gl.s - 90), b = Math.min(src.length, gl.e + 90);
    const quote = gl.pi >= 0 ? (a > 0 ? "…" : "") + highlight(src.slice(a, b), gl.s - a, gl.e - a) + (b < src.length ? "…" : "") : "";
    addMsg("a", `<b>${esc(it.answer)}</b>${quote ? `<div class="cite">Source passage [${gl.pi + 1}]: ${quote}</div>` : ""}<div class="meta"><span class="chip g">p(correct) ${it.p.toFixed(2)}</span><span class="chip more">${pol.stop + 1} round${pol.stop ? "s" : ""} · ${q.iters[pol.stop].K} passages</span></div>`);
    CH.stats.ans++; if (it.correct) CH.stats.right++;
    addMsg("sys", `check against the gold answer “${esc(q.gold)}”: ${it.correct ? "✓ right" : "✗ wrong"}`);
  } else {
    addMsg("esc", `I couldn't verify an answer in the documents with enough confidence (p = ${it.p.toFixed(2)}, I need ≥ ${cut.toFixed(2)}), so I've passed your question to a human agent.<details style="margin-top:6px"><summary class="note" style="cursor:pointer">My best guess</summary>${esc(it.answer)}</details>`);
    CH.stats.esc++;
    addMsg("sys", `gold answer “${esc(q.gold)}”: handing over ${it.correct ? "cost one automatic answer that would have been right" : "avoided a wrong answer"}`);
  }
  chatStatus(); CH.busy = false;
}

/* =================================================================== cost */
function costInit() { ["costQ", "costP"].forEach(id => $(id).addEventListener("input", costRender)); costRender(); }
function costRender() {
  const S = DATA.settings[CH.set], qd = Math.round(Math.pow(10, +$("costQ").value)), price = Math.max(0, +$("costP").value || 0);
  $("costQv").textContent = qd.toLocaleString("en-US");
  const rows = [["static_k15", "Static, K=15", "var(--muted)"], ["static_k10", "Static, K=10", "var(--muted)"], ["static_k5", "Static, K=5", "var(--muted)"],
    ["abrag", "Baseline loop", "var(--b)"], ["gabrag", "G-ABRAG", "var(--g)"], ["gabrag_free_best", "G-ABRAG + best", "var(--hl)"]];
  const cost = k => qd * 30 * S.tokens[k].prompt / 1e6 * price, mx = Math.max(...rows.map(([k]) => cost(k)), 1e-9);
  $("costRows").innerHTML = `<div class="cost-row" style="font:600 11px var(--f-mono);color:var(--muted);text-transform:uppercase"><span>Method</span><span>monthly input cost</span><span style="text-align:right">$ / month</span><span style="text-align:right">EM</span></div>` +
    rows.map(([k, n, c]) => `<div class="cost-row"><span>${n}</span><span class="t"><i style="width:${cost(k) / mx * 100}%;background:${c}"></i></span><span class="num" style="text-align:right">$${cost(k).toLocaleString("en-US", {maximumFractionDigits: 0})}</span><span class="num" style="text-align:right">${S.methods[k].EM.toFixed(1)}</span></div>`).join("");
  const save = 1 - S.tokens.gabrag.prompt / S.tokens.static_k15.prompt;
  $("costNote").textContent = `${S.label}: G-ABRAG reads ${Math.round(S.tokens.gabrag.prompt)} prompt tokens per question on average against ${Math.round(S.tokens.static_k15.prompt)} for always reading 15 passages, ${pct(save, 0)} fewer, with ${S.methods.gabrag.EM.toFixed(1)} vs ${S.methods.static_k15.EM.toFixed(1)} EM. The lexical grounding test adds no tokens.`;
}

/* =================================================================== copy */
const CODE = `import math, re, string
from collections import Counter

PUNCT = set(string.punctuation)
def normalize(s):
    s = "".join(c for c in s.lower() if c not in PUNCT)
    return " ".join(re.sub(r"\\b(a|an|the)\\b", " ", s).split())

def g_lex(answer, passages, slack=2):
    a = normalize(answer).split()
    if not a: return 0.0, False
    need, L, best = Counter(a), len(a), 0.0
    for p in passages:
        t = normalize(p).split()
        if f" {' '.join(a)} " in f" {' '.join(t)} ": return 1.0, True
        for w in range(L, min(L + slack, len(t)) + 1):
            for i in range(len(t) - w + 1):
                ov = sum((Counter(t[i:i + w]) & need).values())
                best = max(best, 2 * ov / (w + L))
    return best, False

# G-ABRAG lexical-only calibrator (weights learned on our dev split; refit on your own data)
W = __W__
B = __B__

def p_correct(answer, passages, token_logprobs, rerank_scores):
    s1 = sum(math.exp(l) for l in token_logprobs) / len(token_logprobs)
    lo, hi = min(rerank_scores), max(rerank_scores)
    z = [(r - lo) / (hi - lo) for r in rerank_scores] if hi > lo else [0.0]
    s3 = sum((v - sum(z) / len(z)) ** 2 for v in z) / len(z)
    gl, exact = g_lex(answer, passages)
    x = {"S1": s1, "S3": s3, "g_lex": gl, "exact": float(exact), "K": len(passages)}
    return 1 / (1 + math.exp(-(B + sum(W[f] * x[f] for f in W))))

# in your RAG loop:  if p_correct(...) >= TAU: return the answer  else: fetch 5 more passages`;
function copyInit() {
  const M = DATA.settings[0].model_nonli;
  const W = "{" + M.features.map(f => `"${f}": ${M.coef_raw[f].toFixed(4)}`).join(", ") + "}";
  $("codeBlock").textContent = CODE.replace("__W__", W).replace("__B__", M.intercept_raw.toFixed(4));
  const wire = (btn, src, msg) => $(btn).onclick = async () => {
    try { await navigator.clipboard.writeText($(src).textContent); $(msg).textContent = "Copied to the clipboard."; }
    catch (e) { $(msg).textContent = "The browser blocked copying; select the text and copy it by hand."; }
  };
  wire("copyCode", "codeBlock", "copyMsg"); wire("copyCite", "citeBlock", "citeMsg");
}

/* =================================================================== presenter tour */
const TOUR = [
  {sel: ".swarm-card", t: "Every dot is a real test answer", p: "Green answers are exactly right, rose ones are wrong. Watch them move when we switch from the baseline's score to G-ABRAG's probability: the green dots gather on the right.",
   act: async () => { swarmMode("hand"); await sleep(1600); swarmMode("p"); }},
  {sel: "#chartRel", t: "The baseline's score is not a probability", p: "On the reliability chart the orange line sits far from the diagonal; G-ABRAG's green line follows it. That is what calibrated means."},
  {sel: ".pipe-card", t: "Where G-ABRAG plugs in", p: "Retrieval and the language model stay the same. The answer is grounded in the evidence, the signals go through the calibrator, and the decision uses a real probability.",
   act: () => pipeInit.show && pipeInit.show(3)},
  {sel: "#demo .stage", t: "A real question, round by round", p: "Round 1: the baseline is confident about a wrong answer and stops. G-ABRAG sees the answer is not a span of the evidence, reads five more passages and returns the right one.",
   act: () => { const S = DATA.settings[0]; const i = S.demo.findIndex(q => q.tag === "gabrag_wins" && runPolicies(q, S).baseline.stop === 0 && !q.iters[0].correct); selectDemo(0, Math.max(0, i)); play(); }},
  {sel: "#game .card", t: "Let the audience play", p: "Ask someone to judge the model's answer. The scoreboard compares them with the baseline and with G-ABRAG."},
  {sel: "#lab .lab", t: "Train the model live", p: "We train the calibrator right now in the browser on the dev questions and score it on unseen test questions.",
   act: () => { LAB.feats = new Set(PRESETS.gabrag); document.querySelectorAll("#labFeats .feat").forEach(x => x.setAttribute("aria-pressed", String(LAB.feats.has(x.dataset.f)))); labTrain(); }},
  {sel: "#playground .pg", t: "Try any text", p: "Type your own evidence and candidate answers. The grounding span and the probability update as you type, and the answer arena shows best-answer selection.",
   act: () => loadEx(1)},
  {sel: "#resKpis", t: "The headline results", p: "Better AUROC and far lower calibration error in all four settings; best-answer selection adds 1.7 to 2.8 exact-match points over the baseline."},
  {sel: ".phone", t: "An application: a help-desk assistant", p: "The assistant answers with a cited passage when G-ABRAG is confident and hands the question to a person when it is not.",
   act: () => {
     const S = DATA.settings[CH.set], cut = chatThreshold().g.thr ?? 1;
     const good = (q, k) => { const pol = runPolicies(q, S).best, it = q.iters[pol.pick]; return !CH.used.has(k) && it.correct && it.p >= cut && pol.stop > 0; };
     let i = S.demo.findIndex(good);
     if (i < 0) i = S.demo.findIndex((q, k) => !CH.used.has(k));
     if (i >= 0) ask(i);
   }},
];
let TI = -1;
function tourInit() {
  $("tourStart").onclick = () => tourGo(0);
  $("tourNext").onclick = () => TI + 1 < TOUR.length ? tourGo(TI + 1) : tourEnd();
  $("tourPrev").onclick = () => TI > 0 && tourGo(TI - 1);
  $("tourClose").onclick = tourEnd;
  addEventListener("keydown", e => { if (TI < 0 || /INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) return; if (e.key === "ArrowRight") $("tourNext").click(); if (e.key === "ArrowLeft") $("tourPrev").click(); if (e.key === "Escape") tourEnd(); });
}
function tourGo(i) {
  document.querySelectorAll(".spot").forEach(x => x.classList.remove("spot"));
  TI = i; const s = TOUR[i], node = document.querySelector(s.sel);
  $("tour").classList.add("on"); $("tourStep").textContent = `STEP ${i + 1} OF ${TOUR.length}`; $("tourT").textContent = s.t; $("tourP").textContent = s.p;
  $("tourNext").textContent = i + 1 < TOUR.length ? "Next" : "Finish";
  if (node) { node.classList.add("spot"); node.scrollIntoView({behavior: REDUCED ? "auto" : "smooth", block: "center"}); }
  if (s.act) setTimeout(() => { try { s.act(); } catch (e) { console.error(e); } }, REDUCED ? 0 : 650);
}
function tourEnd() { TI = -1; $("tour").classList.remove("on"); document.querySelectorAll(".spot").forEach(x => x.classList.remove("spot")); }
