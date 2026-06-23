(function () {
  const charts = {};
  let tooltip = null;

  if (!document.getElementById("chart-enhance-style")) {
    const s = document.createElement("style");
    s.id = "chart-enhance-style";
    s.textContent = `
      .cc canvas,.ac canvas{width:100%;display:block;min-height:170px}
      .donut-rel canvas{min-height:0}
      .br,.at-row,.sev,.sc,.bsc,.hsc{will-change:transform}
    `;
    document.head.appendChild(s);
  }

  function ensureTooltip() {
    if (tooltip) return tooltip;
    tooltip = document.createElement("div");
    tooltip.className = "chart-tooltip-pro";
    tooltip.style.cssText = `
      position:fixed;z-index:10000;pointer-events:none;opacity:0;
      transform:translate(-50%,-115%) scale(.96);transition:opacity .12s ease,transform .12s ease;
      background:rgba(8,14,28,.98);border:1px solid rgba(56,189,248,.35);
      border-radius:8px;padding:.55rem .7rem;box-shadow:0 14px 36px rgba(0,0,0,.45);
      font-family:'JetBrains Mono',monospace;font-size:.68rem;color:#dbeafe;min-width:130px;
    `;
    document.body.appendChild(tooltip);
    return tooltip;
  }

  function showTooltip(html, x, y) {
    const t = ensureTooltip();
    t.innerHTML = html;
    t.style.left = `${x}px`;
    t.style.top = `${y}px`;
    t.style.opacity = "1";
    t.style.transform = "translate(-50%,-115%) scale(1)";
  }

  function hideTooltip() {
    if (!tooltip) return;
    tooltip.style.opacity = "0";
    tooltip.style.transform = "translate(-50%,-115%) scale(.96)";
  }

  function htmlFor(hit) {
    const color = hit.color || "#38bdf8";
    const pct = hit.pct !== undefined ? `<div style="color:#64748b;margin-top:.18rem">${hit.pct}% of total</div>` : "";
    return `
      <div style="display:flex;align-items:center;gap:.4rem;margin-bottom:.22rem">
        <span style="width:8px;height:8px;border-radius:50%;background:${color};display:inline-block"></span>
        <b style="color:#e2e8f0">${hit.label || hit.series || "Value"}</b>
      </div>
      ${hit.series ? `<div style="color:#94a3b8">${hit.series}</div>` : ""}
      <div style="font-size:.86rem;font-weight:800;color:${color}">${hit.value}</div>
      ${pct}`;
  }

  function nearestPoint(meta, mx, my) {
    let best = null;
    (meta.points || []).forEach(p => {
      const d = Math.hypot(mx - p.x, my - p.y);
      if (d < 16 && (!best || d < best.d)) best = { ...p, d };
    });
    return best;
  }

  function barHit(meta, mx, my) {
    return (meta.bars || []).find(b => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h);
  }

  function segmentHit(meta, mx, my) {
    if (!meta.segments || !meta.cx) return null;
    const dx = mx - meta.cx, dy = my - meta.cy;
    const dist = Math.hypot(dx, dy);
    if (dist < meta.ir || dist > meta.r) return null;
    let angle = Math.atan2(dy, dx);
    if (angle < -Math.PI / 2) angle += Math.PI * 2;
    return meta.segments.find(s => angle >= s.start && angle <= s.end);
  }

  function attach(canvas) {
    if (canvas.dataset.chartEnhanced) return;
    canvas.dataset.chartEnhanced = "1";
    canvas.style.width = "100%";
    canvas.style.display = "block";
    canvas.addEventListener("mousemove", e => {
      const meta = charts[canvas.id];
      if (!meta) return;
      const rect = canvas.getBoundingClientRect();
      const sx = canvas.width / rect.width;
      const sy = canvas.height / rect.height;
      const mx = (e.clientX - rect.left) * sx;
      const my = (e.clientY - rect.top) * sy;
      const hit = nearestPoint(meta, mx, my) || barHit(meta, mx, my) || segmentHit(meta, mx, my);
      if (hit) {
        canvas.style.cursor = "crosshair";
        showTooltip(htmlFor(hit), e.clientX, e.clientY);
      } else {
        canvas.style.cursor = "default";
        hideTooltip();
      }
    });
    canvas.addEventListener("mouseleave", hideTooltip);
  }

  window.registerChartMeta = function (canvasId, meta) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    charts[canvasId] = meta || {};
    attach(canvas);
  };

  window.enhanceDashboardInteractions = function () {
    document.querySelectorAll(".sc,.bsc,.bstat .bsc,.hsc,.sev,.br,.at-row,.img-card,.mp-item,.sw-item,.insight-row,.model-card,.pipe-mini").forEach(el => {
      el.style.transition = el.style.transition || "transform .18s ease,border-color .18s ease,box-shadow .18s ease";
      if (!el.dataset.tipAttached) {
        el.dataset.tipAttached = "1";
        el.addEventListener("mouseenter", () => {
          el.style.transform = "translateY(-2px)";
          el.style.boxShadow = "0 12px 30px rgba(0,0,0,.24)";
        });
        el.addEventListener("mouseleave", () => {
          el.style.transform = "";
          el.style.boxShadow = "";
        });
      }
    });
  };
})();
