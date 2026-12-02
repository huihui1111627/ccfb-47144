/* Minimal dependency-free SVG chart helpers. */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const COLORS = ["#60a5fa", "#34d399", "#fbbf24", "#f87171", "#a78bfa",
    "#22d3ee", "#fb923c", "#4ade80", "#f472b6", "#94a3b8"];

  function el(name, attrs = {}, parent) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }

  function tip(html, evt, tipEl) {
    tipEl.innerHTML = html;
    tipEl.style.opacity = 1;
    tipEl.style.left = (evt.clientX + 14) + "px";
    tipEl.style.top = (evt.clientY + 14) + "px";
  }
  function hideTip(tipEl) { tipEl.style.opacity = 0; }

  function ensureTip(root) {
    let t = root.querySelector(".tooltip");
    if (!t) { t = el("div", { class: "tooltip" }); root.appendChild(t); }
    return t;
  }

  // Vertical grouped/single bar chart. data: [{label, value, color?, sub?}]
  function barChart(node, data, opts = {}) {
    clear(node);
    const W = node.clientWidth || 640, H = opts.height || 280;
    const pad = { l: 46, r: 14, t: 14, b: 70 };
    const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}` }, node);
    const max = Math.max(...data.map(d => d.value), opts.minMax || 1) * 1.1;
    const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
    const bw = Math.max(4, iw / data.length * 0.68);
    const tipEl = ensureTip(node);
    // y grid
    for (let g = 0; g <= 4; g++) {
      const y = pad.t + ih - ih * g / 4;
      el("line", { x1: pad.l, x2: W - pad.r, y1: y, y2: y, class: "grid-line" }, svg);
      el("text", { x: pad.l - 6, y: y + 3, "text-anchor": "end" }, svg)
        .textContent = opts.pct ? ((max * g / 4 * 100).toFixed(0) + "%") : fmt(max * g / 4);
    }
    data.forEach((d, i) => {
      const x = pad.l + iw * (i + 0.5) / data.length - bw / 2;
      const h = ih * (d.value / max);
      const y = pad.t + ih - h;
      const r = el("rect", {
        x, y, width: bw, height: Math.max(0, h), rx: 3,
        fill: d.color || COLORS[i % COLORS.length],
      }, svg);
      r.addEventListener("mousemove", e => tip(
        `<b>${d.label}</b><br>${opts.name || "值"}: ${opts.pct ? (d.value * 100).toFixed(1) + "%" : fmt(d.value)}${d.sub ? "<br>" + d.sub : ""}`, e, tipEl));
      r.addEventListener("mouseleave", () => hideTip(tipEl));
      const lbl = el("text", {
        x: x + bw / 2, y: H - pad.b + 14, "text-anchor": "middle",
        transform: `rotate(-28 ${x + bw / 2} ${H - pad.b + 14})`,
      }, svg);
      lbl.textContent = d.label;
      lbl.style.fontSize = "10px";
    });
  }

  // Horizontal stacked bar (used for segment map). segments: [{w,color,title,label}]
  function stackedBar(node, segments, opts = {}) {
    clear(node);
    const W = node.clientWidth || 640, H = opts.height || 56;
    const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}` }, node);
    const total = segments.reduce((a, s) => a + s.w, 0) || 1;
    const tipEl = ensureTip(node);
    let x = 0;
    segments.forEach(s => {
      const w = W * s.w / total;
      const r = el("rect", { x, y: 8, width: Math.max(0.5, w), height: 30, fill: s.color }, svg);
      r.addEventListener("mousemove", e => tip(
        `<b>${s.title}</b><br>token: ${s.lo}–${s.hi} (${s.w})<br>${s.desc || ""}`, e, tipEl));
      r.addEventListener("mouseleave", () => hideTip(tipEl));
      if (w > 26) el("text", { x: x + w / 2, y: 27, "text-anchor": "middle" }, svg)
        .textContent = s.label || "";
      x += w;
    });
  }

  // Multi-line chart. series: [{name,color,points:[{x,y}]}], x labels via xfmt
  function lineChart(node, series, opts = {}) {
    clear(node);
    const W = node.clientWidth || 640, H = opts.height || 280;
    const pad = { l: 48, r: opts.rightAxis ? 48 : 14, t: 16, b: 40 };
    const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}` }, node);
    const allY = series.flatMap(s => s.points.map(p => p.y));
    const maxY = opts.ymax != null ? opts.ymax : Math.max(...allY, 1) * 1.1;
    const n = Math.max(...series.map(s => s.points.length), 1);
    const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
    const tipEl = ensureTip(node);
    for (let g = 0; g <= 4; g++) {
      const y = pad.t + ih - ih * g / 4;
      el("line", { x1: pad.l, x2: W - pad.r, y1: y, y2: y, class: "grid-line" }, svg);
      el("text", { x: pad.l - 6, y: y + 3, "text-anchor": "end" }, svg)
        .textContent = opts.pct ? (maxY * g / 4 * 100).toFixed(0) + "%" : fmt(maxY * g / 4);
    }
    series.forEach((s, si) => {
      const pts = s.points.map((p, i) => {
        const x = pad.l + (n === 1 ? iw / 2 : iw * i / (n - 1));
        const y = pad.t + ih - ih * (p.y / maxY);
        return { x, y, p };
      });
      const path = pts.map((p, i) => (i ? "L" : "M") + p.x.toFixed(1) + " " + p.y.toFixed(1)).join(" ");
      el("path", { d: path, fill: "none", stroke: s.color || COLORS[si % COLORS.length],
        "stroke-width": 2 }, svg);
      pts.forEach(pt => {
        const c = el("circle", { cx: pt.x, cy: pt.y, r: 3,
          fill: s.color || COLORS[si % COLORS.length] }, svg);
        c.addEventListener("mousemove", e => tip(
          `<b>${s.name}</b><br>${opts.xfmt ? opts.xfmt(pt.p.x) : pt.p.x}<br>` +
          `${opts.pct ? (pt.p.y * 100).toFixed(1) + "%" : fmt(pt.p.y)}`, e, tipEl));
        c.addEventListener("mouseleave", () => hideTip(tipEl));
      });
    });
    // x ticks (sparse)
    const ref = series[0].points;
    const step = Math.max(1, Math.floor(ref.length / 8));
    ref.forEach((p, i) => {
      if (i % step !== 0 && i !== ref.length - 1) return;
      const x = pad.l + (n === 1 ? iw / 2 : iw * i / (n - 1));
      const t = el("text", { x, y: H - pad.b + 16, "text-anchor": "middle" }, svg);
      t.textContent = opts.xfmt ? opts.xfmt(p.x) : p.x;
      t.style.fontSize = "10px";
    });
    // legend
    let lx = pad.l;
    series.forEach((s, si) => {
      el("rect", { x: lx, y: 2, width: 10, height: 10, fill: s.color || COLORS[si % COLORS.length] }, svg);
      const t = el("text", { x: lx + 14, y: 11 }, svg);
      t.textContent = s.name; t.style.fontSize = "11px";
      lx += 16 + s.name.length * 7 + 14;
    });
  }

  function fmt(v) {
    if (v >= 1e6) return (v / 1e6).toFixed(1) + "M";
    if (v >= 1e3) return (v / 1e3).toFixed(1) + "k";
    return Math.round(v * 100) / 100 + "";
  }

  window.Charts = { barChart, stackedBar, lineChart, COLORS, el, clear };
})();
