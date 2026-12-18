"use strict";
const $ = (id) => document.getElementById(id);
const getJSON = (u) => fetch(u).then((r) => { if (!r.ok) throw new Error(u + " " + r.status); return r.json(); });

// ---- tabs ----
document.querySelectorAll("nav button").forEach((b) => b.onclick = () => {
  document.querySelectorAll("nav button, .tab").forEach((e) => e.classList.remove("active"));
  b.classList.add("active"); $(b.dataset.tab).classList.add("active");
  if (b.dataset.tab === "graph") loadGraph();
  if (b.dataset.tab === "dag") loadDag();
  if (b.dataset.tab === "ops") refreshOps();
});

// ---- health ----
async function health() {
  const p = $("health");
  try {
    const h = await getJSON("/health");
    p.textContent = `${h.status} · breaker ${h.breaker} · hop cap ${h.hop_cap}`;
    p.className = "pill " + (h.status === "ok" && h.breaker !== "open" ? "ok" : "bad");
  } catch { p.textContent = "unreachable"; p.className = "pill bad"; }
}

// ---- ask ----
$("qform").onsubmit = async (e) => {
  e.preventDefault();
  $("answer").textContent = "Thinking…";
  const body = { query: $("q").value };
  if ($("hops").value) body.max_hops = Number($("hops").value);
  try {
    const r = await fetch("/query", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json();
    $("raw").textContent = JSON.stringify(j, null, 2);
    $("answer").textContent = r.ok ? (j.answer ?? j.response ?? JSON.stringify(j, null, 2)) : `Error ${r.status}: ${JSON.stringify(j)}`;
  } catch (err) { $("answer").textContent = "Request failed: " + err.message; }
  health();
};

// ---- 3D graph (pure canvas, no external libs so it works offline) ----
const COLORS = ["#3fb6a8", "#e3b341", "#bc8cff", "#ff7b72", "#79c0ff", "#56d364", "#f778ba", "#ffa657"];
let G = null, rotX = 0.4, rotY = 0.6, zoom = 1, raf = 0;

async function loadGraph() {
  if (!G) {
    const d = await getJSON("/graph/" + (new URLSearchParams(location.search).get("tenant") || "hospital_demo"));
    const types = [...new Set(d.nodes.map((n) => n.type))];
    const idx = new Map();
    d.nodes.forEach((n, i) => {
      const a = (i / d.nodes.length) * Math.PI * 2, z = Math.random() * 2 - 1;
      Object.assign(n, { x: Math.cos(a) * 150, y: Math.sin(a) * 150, z: z * 150, vx: 0, vy: 0, vz: 0, c: COLORS[types.indexOf(n.type) % COLORS.length] });
      idx.set(n.id, n);
    });
    const links = d.links.map((l) => ({ ...l, s: idx.get(l.source), t: idx.get(l.target) })).filter((l) => l.s && l.t);
    G = { nodes: d.nodes, links };
    $("legend").innerHTML = types.map((t, i) => `<span><i style="background:${COLORS[i % COLORS.length]}"></i>${t}</span>`).join("");
    for (let i = 0; i < 250; i++) layout();
  }
  cancelAnimationFrame(raf); draw();
}

function layout() {            // small force-directed layout in 3D
  const N = G.nodes;
  for (let i = 0; i < N.length; i++) for (let j = i + 1; j < N.length; j++) {
    const a = N[i], b = N[j];
    let dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z, d2 = dx * dx + dy * dy + dz * dz + 0.01, f = 900 / d2, d = Math.sqrt(d2);
    a.vx += dx / d * f; a.vy += dy / d * f; a.vz += dz / d * f; b.vx -= dx / d * f; b.vy -= dy / d * f; b.vz -= dz / d * f;
  }
  for (const l of G.links) {
    const a = l.s, b = l.t, dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z, d = Math.sqrt(dx * dx + dy * dy + dz * dz) + 0.01, f = (d - 60) * 0.02;
    a.vx += dx / d * f; a.vy += dy / d * f; a.vz += dz / d * f; b.vx -= dx / d * f; b.vy -= dy / d * f; b.vz -= dz / d * f;
  }
  for (const n of N) { n.x += n.vx * 0.5; n.y += n.vy * 0.5; n.z += n.vz * 0.5; n.vx *= 0.6; n.vy *= 0.6; n.vz *= 0.6; n.x *= 0.99; n.y *= 0.99; n.z *= 0.99; }
}

function project(n, W, H) {
  const cy = Math.cos(rotY), sy = Math.sin(rotY), cx = Math.cos(rotX), sx = Math.sin(rotX);
  let x = n.x * cy + n.z * sy, z = -n.x * sy + n.z * cy, y = n.y * cx - z * sx; z = n.y * sx + z * cx;
  const p = 500 / (500 + z) * zoom * 1.6;
  return { x: W / 2 + x * p, y: H / 2 + y * p, z, p };
}

function draw() {
  const cv = $("g3d"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const P = new Map(G.nodes.map((n) => [n, project(n, W, H)]));
  ctx.strokeStyle = "rgba(139,152,165,.35)"; ctx.lineWidth = 1;
  for (const l of G.links) { const a = P.get(l.s), b = P.get(l.t); ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); }
  for (const n of [...G.nodes].sort((a, b) => P.get(b).z - P.get(a).z)) {
    const p = P.get(n); ctx.fillStyle = n.c; ctx.beginPath(); ctx.arc(p.x, p.y, 4 * p.p, 0, 7); ctx.fill();
    ctx.fillStyle = "#e6edf3"; ctx.font = `${Math.max(9, 11 * p.p)}px sans-serif`; ctx.fillText(n.name, p.x + 6, p.y + 3);
  }
  if ($("graph").classList.contains("active")) raf = requestAnimationFrame(draw);
}

(() => {
  const cv = $("g3d"); let down = false, lx = 0, ly = 0;
  cv.onmousedown = (e) => { down = true; lx = e.clientX; ly = e.clientY; };
  window.onmouseup = () => down = false;
  window.onmousemove = (e) => { if (down) { rotY += (e.clientX - lx) * 0.01; rotX += (e.clientY - ly) * 0.01; lx = e.clientX; ly = e.clientY; } };
  cv.onwheel = (e) => { e.preventDefault(); zoom = Math.min(4, Math.max(0.3, zoom * (e.deltaY < 0 ? 1.1 : 0.9))); };
})();

// ---- LangGraph DAG: layered layout from the compiled graph ----
async function loadDag() {
  const d = await getJSON("/dag"), cv = $("dagc"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
  const ids = d.nodes.map((n) => n.id), depth = Object.fromEntries(ids.map((i) => [i, 0]));
  for (let k = 0; k < ids.length; k++) for (const e of d.edges) if (e.source !== e.target && depth[e.target] < depth[e.source] + 1 && depth[e.source] + 1 < ids.length) depth[e.target] = depth[e.source] + 1;
  const cols = {}; ids.forEach((i) => (cols[depth[i]] ||= []).push(i));
  const maxD = Math.max(...Object.values(depth)), pos = {};
  for (const [dp, list] of Object.entries(cols)) list.forEach((id, i) => pos[id] = { x: 70 + (W - 140) * (dp / Math.max(1, maxD)), y: H * (i + 1) / (list.length + 1) });
  ctx.clearRect(0, 0, W, H); ctx.lineWidth = 1.2;
  for (const e of d.edges) {
    const a = pos[e.source], b = pos[e.target]; if (!a || !b) continue;
    ctx.setLineDash(e.conditional ? [5, 4] : []); ctx.strokeStyle = e.conditional ? "#e3b341" : "#8b98a5";
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
  }
  ctx.setLineDash([]);
  for (const id of ids) {
    const p = pos[id]; ctx.fillStyle = "#22303f"; ctx.strokeStyle = "#3fb6a8"; ctx.beginPath(); ctx.roundRect(p.x - 48, p.y - 13, 96, 26, 6); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#e6edf3"; ctx.font = "11px sans-serif"; ctx.textAlign = "center"; ctx.fillText(id, p.x, p.y + 4);
  }
  ctx.textAlign = "start";
}

// ---- ops dashboard ----
function tile(label, value, bad) { return `<div class="tile${bad ? " bad" : ""}"><b>${value}</b><span>${label}</span></div>`; }
function metric(text, name) { const m = text.match(new RegExp("^" + name + "(?:\\{[^}]*\\})? ([0-9.eE+-]+)$", "m")); return m ? Number(m[1]) : null; }

async function refreshOps() {
  try {
    const [sre, kpi, met, rca] = await Promise.all([getJSON("/sre"), getJSON("/kpis"), fetch("/metrics").then((r) => r.text()), fetch("/rca").then((r) => r.text())]);
    const T = [
      tile("P95 latency (ms)", sre.p95_ms, sre.p95_ms > 2500),
      tile("Error rate", ((sre.error_rate ?? 0) * 100).toFixed(1) + "%", sre.error_rate >= 0.5),
      tile("Breaker", sre.breaker, sre.breaker === "open"),
      tile("Hop cap", sre.hop_cap), tile("Fallback model", sre.fallback_model ? "on" : "off"),
      tile("Cache hit ratio", ((metric(met, "hgr_semantic_cache_hit_ratio") ?? 0) * 100).toFixed(1) + "%"),
      tile("Token reduction (overall)", (metric(met, "hgr_token_reduction_pct_overall") ?? 0) + "%"),
      tile("In-flight", metric(met, "hgr_inflight") ?? 0),
    ];
    for (const [k, v] of Object.entries(kpi || {})) {            // each KPI is {measured values..., target}
      const vals = Object.entries(v).filter(([n]) => n !== "target").map(([n, x]) => `${n.replace(/_/g, " ")}: ${x}`).join(" · ");
      T.push(tile(`${k.replace(/_/g, " ")} (target ${v.target})`, vals || "n/a"));
    }
    $("tiles").innerHTML = T.join("");
    $("incidents").textContent = (sre.incidents || []).map((i) => `${i.kind ?? i.type}: ${i.detail ?? i.message ?? JSON.stringify(i)}`).join("\n") || "none";
    $("rca").textContent = rca;
  } catch (e) { $("tiles").innerHTML = tile("dashboard error", e.message, true); }
}

health(); setInterval(health, 5000);
setInterval(() => $("ops").classList.contains("active") && refreshOps(), 3000);
