/* Dashboard controller: fetches API artifacts and renders the four views. */
const api = (p) => fetch(p).then(r => r.json());
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const pct = (x) => (x == null ? "—" : (x * 100).toFixed(1) + "%");
const pp = (x) => (x == null ? "—" : "+" + x.toFixed(1) + "pp");

const FLAW_COLOR = {
  F1: "#f87171", F2: "#fb923c", F3: "#f472b6", F4: "#fbbf24", F5: "#a78bfa",
  F6: "#f87171", F7: "#fb923c", F8: "#f472b6", F10: "#fbbf24", F9: "#34d399",
};

// ---- tab switching
$$(".tab").forEach(b => b.addEventListener("click", () => {
  $$(".tab").forEach(x => x.classList.remove("active"));
  $$(".tab-panel").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  $("#tab-" + b.dataset.tab).classList.add("active");
  window.dispatchEvent(new Event("resize")); // re-fit SVG widths
}));

function flawTags(ids, catalog) {
  if (!ids || !ids.length) return '<span class="tag ok">无（对照组 F9）</span>';
  return ids.map(f => {
    const c = catalog[f] || {};
    return `<span class="tag flaw" title="${c.label || ""}">${f} ${c.label || ""}</span>`;
  }).join("");
}

async function renderOverview() {
  const o = await api("/api/overview");
  const m = o.meta;
  $("#meta").textContent =
    `${m.total_requests.toLocaleString()} 条请求 · ${m.days} 天 · ${m.vocab_size} 词表 BPE 分词 · ` +
    `块大小 ${m.block_size} token · ${m.sim_params.n_gpus} GPU · 每台缓存 ${m.sim_params.block_capacity} 块 · ` +
    `prefill ${m.sim_params.prefill_ms_per_token} ms/token`;

  const b = o.baseline, c = o.combined;
  const dHit = (c.token_hit_rate - b.token_hit_rate) * 100;
  const dTtft = b.ttft_mean_ms - c.ttft_mean_ms;
  $("#kpi-row").innerHTML = [
    kpi("基线 token 命中率", pct(b.token_hit_rate), `${b.requests.toLocaleString()} 请求`),
    kpi("组合改造后命中率", pct(c.token_hit_rate), pp(dHit) + " 相对基线", dHit >= 0),
    kpi("基线 TTFT 均值", b.ttft_mean_ms + " ms", `p95 ${b.ttft_p95_ms} ms`),
    kpi("组合改造后 TTFT", c.ttft_mean_ms + " ms", `↓ ${dTtft.toFixed(0)} ms`, true),
    kpi("仅加缓存(S1)命中率", o.scenario_headers[1].summary.token_hit_rate,
      "对照：不调代码只加显存"),
    kpi("GPU 负载 CV(组合)", c.gpu_request_cv, "越小越均衡"),
  ].join("");

  // scenario table + charts
  const tbody = $("#scenario-table tbody");
  tbody.innerHTML = o.scenario_headers.map(s => {
    const x = s.summary;
    return `<tr>
      <td><b>${s.id}</b><br><span style="color:var(--muted)">${s.title}</span></td>
      <td>${barCell(x.token_hit_rate)}</td>
      <td>${pct(x.request_full_hit_rate)}</td>
      <td>${x.ttft_mean_ms}</td><td>${x.ttft_p95_ms}</td>
      <td>${x.queue_p95_ms}</td><td>${x.gpu_request_cv}</td>
      <td>${x.gpu_requests.join(" / ")}</td></tr>`;
  }).join("");

  Charts.barChart($("#chart-hit"), o.scenario_headers.map(s => ({
    label: s.id.split("-")[0], value: s.summary.token_hit_rate,
    color: s.id.startsWith("S0") ? "#f87171" : s.id.startsWith("S7") ? "#34d399" : "#60a5fa",
    sub: s.title,
  })), { pct: true, name: "命中率", height: 260 });

  Charts.barChart($("#chart-ttft"), o.scenario_headers.map(s => ({
    label: s.id.split("-")[0], value: s.summary.ttft_mean_ms,
    color: s.id.startsWith("S0") ? "#f87171" : s.id.startsWith("S7") ? "#34d399" : "#fbbf24",
    sub: s.title,
  })), { name: "TTFT 均值 ms", height: 260 });

  // loss ledger
  const led = (await api("/api/attribution"));
  const flawRows = Object.entries(led.loss_ledger.per_flaw_potential_tokens)
    .filter(([, v]) => v > 0)
    .sort((a, z) => z[1] - a[1])
    .map(([f, v]) => ({
      label: f, value: v, color: FLAW_COLOR[f] || "#60a5fa",
      sub: (led.flaw_catalog[f] || {}).label || "",
    }));
  const struct = [
    { label: "冷启动", value: led.loss_ledger.cold_start_tokens, color: "#94a3b8", sub: "每个前缀第一次必然未命中" },
    { label: "多机分散", value: led.loss_ledger.spreading_loss_tokens, color: "#22d3ee", sub: "同前缀在多台各存一份" },
    { label: "容量淘汰", value: led.loss_ledger.eviction_loss_tokens, color: "#fb923c", sub: "缓存块被 LRU 挤出" },
  ];
  Charts.barChart($("#chart-ledger"), flawRows.concat(struct),
    { name: "损失 token", height: 300 });

  // GPU table
  $("#gpu-table tbody").innerHTML = o.gpu_baseline.map((g, i) => {
    const g2 = o.gpu_combined[i];
    return `<tr><td>GPU ${g.gpu_id}</td><td>${g.lookups} → ${g2.lookups}</td>
      <td>${pct(g.utilization)} → ${pct(g2.utilization)}</td>
      <td>${g.full_hits} → ${g2.full_hits}</td>
      <td>${g.partial_hits} → ${g2.partial_hits}</td>
      <td>${g.misses} → ${g2.misses}</td>
      <td>${g.blocks_evicted} → ${g2.blocks_evicted}</td>
      <td>${g.blocks_cached}/${g.block_capacity} → ${g2.blocks_cached}/${g2.block_capacity}</td></tr>`;
  }).join("");
}

function kpi(label, value, sub, good) {
  return `<div class="kpi"><div class="label">${label}</div>
    <div class="value ${good ? "up" : ""}">${value}</div><div class="sub">${sub || ""}</div></div>`;
}

function barCell(rate) {
  const cls = rate >= 0.8 ? "good" : rate >= 0.5 ? "warn" : "bad";
  return `<span class="bar-cell"><span class="mini-bar ${cls}" style="width:${Math.round(rate * 100)}px"></span> ${pct(rate)}</span>`;
}

async function renderCallers() {
  const d = await api("/api/callers");
  const cat = d.flaw_catalog;
  $("#caller-table tbody").innerHTML = d.callers.map(c => `
    <tr data-cid="${c.caller_id}">
      <td><b>${c.name}</b><br><span style="color:var(--muted)">${c.caller_id}</span></td>
      <td><span class="tag line">${c.line}</span></td>
      <td>${c.requests.toLocaleString()}</td>
      <td>${flawTags(c.planted_flaws.filter(f => f !== "F9"), cat)}</td>
      <td>${flawTags(c.detected_flaw_ids, cat)}</td>
      <td>${c.detection_match ? '<span class="tag ok">✓ 一致</span>' : '<span class="tag flaw">✗ 不一致</span>'}</td>
      <td>${barCell(c.baseline_hit_rate)}</td>
      <td class="up" style="color:var(--good)">${pp(c.total_hit_rate_gain_pp)}</td>
      <td>${pct(c.expected_hit_rate_after)}</td>
    </tr>`).join("");
  $$("#caller-table tbody tr").forEach(tr =>
    tr.addEventListener("click", () => renderCallerDetail(tr.dataset.cid)));
}

async function renderCallerDetail(cid) {
  const d = await api("/api/caller/" + cid);
  const node = $("#caller-detail");
  node.classList.remove("hidden");
  const a = d.advice;
  const det = d.detection;
  const rec = d.flaw_recovery_tokens;
  const items = a.advice.map(it => `
    <div class="advice-item">
      <div><span class="tag flaw">${it.flaw_id}</span> <b>${it.title}</b>
        <span class="gain">可回收 ${it.hit_rate_gain_pp.toFixed(1)} 个百分点</span>
        （${it.recoverable_tokens.toLocaleString()} token）</div>
      <div class="where">改哪：${it.where_to_change}</div>
      <div>${it.how_to_fix}</div>
      ${it.detected.evidence ? `<div style="color:var(--muted);font-size:12px;margin-top:4px">线报证据：${
        it.detected.evidence.slice(0, 2).map(e => "<code>" + e + "</code>").join("；")}</div>` : ""}
    </div>`).join("");
  const firstDiv = det.first_divergence_token_median != null
    ? `<p>同调用方相邻请求首个不同 token 的中位数位置：<b>${det.first_divergence_token_median}</b>
       （越小说明越早失配，前缀浪费越严重）</p>` : "";
  const overlapNote = a.per_flaw_gains_overlap
    ? `<p style="color:var(--warn);font-size:12.5px">注意：该调用方有多个头部缺陷，单个缺陷的百分点收益存在重叠（每个缺陷单独都足以打断同一段前缀），<b>不可相加</b>；总收益以“全部修复后命中率”为准。</p>`
    : "";
  node.innerHTML = `<h2 style="margin-top:6px">${a.name}（${cid}）改写建议</h2>
    <p>基线命中率 ${pct(a.baseline_hit_rate)}，按建议全部改造后预计 ${pct(a.expected_hit_rate_after)}（合计 +${a.total_hit_rate_gain_pp.toFixed(1)}pp）。</p>
    ${overlapNote}${firstDiv}${items}`;
  node.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function renderSegment() {
  const d = await api("/api/callers");
  const sel = $("#segment-select");
  if (!sel.options.length) {
    d.callers.forEach(c => {
      const o = document.createElement("option");
      o.value = c.caller_id; o.textContent = c.name + " (" + c.caller_id + ")";
      sel.appendChild(o);
    });
    sel.addEventListener("change", () => drawSegment(sel.value));
  }
  drawSegment(sel.value || d.callers[0].caller_id);
}

async function drawSegment(cid) {
  const v = await api("/api/segment/" + cid);
  if (!v.segments) return;
  $("#segment-legend").innerHTML =
    `<span><span class="swatch" style="background:var(--good)"></span>跨请求稳定（可复用前缀）</span>
     <span><span class="swatch" style="background:var(--bad)"></span>易变（破坏前缀）</span>
     <span><span class="swatch" style="background:var(--warn)"></span>当前用户输入</span>`;
  const segs = v.segments.map(s => {
    let color = "var(--good)", cls = "seg-stable";
    if (!s.stable) { color = s.kind === "user_turn" ? "var(--warn)" : "var(--bad)"; cls = s.kind === "user_turn" ? "seg-neutral" : "seg-volatile"; }
    return { w: s.n_tokens, color, lo: s.token_start, hi: s.token_end,
      title: s.kind + (s.flaw ? " [" + s.flaw + "]" : ""),
      desc: (s.role || "") + " · " + s.text_preview, label: s.kind };
  });
  Charts.stackedBar($("#segment-bar"), segs, { height: 60 });
  $("#segment-table tbody").innerHTML = v.segments.map((s, i) => `
    <tr><td>${i + 1}</td><td><code>${s.kind}</code></td><td>${s.role}</td>
    <td>${s.flaw ? '<span class="tag flaw">' + s.flaw + "</span>" : "—"}</td>
    <td>${s.stable ? '<span class="tag ok">稳定</span>' : '<span class="tag flaw">易变</span>'}</td>
    <td>${s.token_start}–${s.token_end}（${s.n_tokens}）</td>
    <td style="white-space:normal;max-width:420px">${s.text_preview}</td></tr>`).join("");
}

async function renderTimeseries() {
  const sc = await api("/api/scenarios");
  const sel = $("#ts-select");
  if (!sel.options.length) {
    sc.scenarios.forEach(s => {
      const o = document.createElement("option");
      o.value = s.id; o.textContent = s.id + " " + s.title; sel.appendChild(o);
    });
    sel.value = "S0-baseline";
    sel.addEventListener("change", () => drawTs(sel.value));
  }
  // caller select
  const csel = $("#ts-caller-select");
  if (!csel.options.length) {
    const d = await api("/api/callers");
    d.callers.forEach(c => {
      const o = document.createElement("option");
      o.value = c.caller_id; o.textContent = c.name; csel.appendChild(o);
    });
    csel.addEventListener("change", () => drawTsCaller(sel.value, csel.value));
  }
  await drawTs(sel.value);
  await drawTsCaller(sel.value, csel.value);
}

function xfmt(ts) {
  const dt = new Date(ts * 1000);
  return (dt.getMonth() + 1) + "/" + dt.getDate() + " " +
    String(dt.getHours()).padStart(2, "0") + ":" + String(dt.getMinutes()).padStart(2, "0");
}

async function drawTs(sid) {
  const d = await api("/api/timeseries?scenario=" + sid);
  const ts = d.timeseries;
  Charts.lineChart($("#chart-ts-hit"), [
    { name: "token 命中率", color: "#60a5fa",
      points: ts.map(b => ({ x: b.ts, y: b.token_hit_rate })) },
  ], { pct: true, xfmt, height: 260 });
  Charts.lineChart($("#chart-ts-ttft"), [
    { name: "TTFT 均值 ms", color: "#fbbf24",
      points: ts.map(b => ({ x: b.ts, y: b.ttft_mean_ms })) },
  ], { xfmt, height: 240 });
}

async function drawTsCaller(sid, cid) {
  const d = await api("/api/timeseries?scenario=" + sid);
  const bins = d.timeseries.filter(b => b.callers[cid]);
  Charts.lineChart($("#chart-ts-caller"), [
    { name: cid + " 命中率", color: "#34d399",
      points: bins.map(b => ({ x: b.ts, y: b.callers[cid].token_hit_rate })) },
  ], { pct: true, xfmt, height: 240 });
}

renderOverview();
renderCallers();
renderSegment();
renderTimeseries();
