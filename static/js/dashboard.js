/* ═══════════════════════════════════════════════════════
   dashboard.js — Dashboard & History Logic
   ★ Step 4: Search/filter history table
   ★ Step 5: Line chart — defects over time
   ═══════════════════════════════════════════════════════ */

// ── Sidebar ───────────────────────────────────────────
function toggleSidebar() {
    const s = document.getElementById("sidebar");
    const m = document.getElementById("mainContent");
    const b = document.getElementById("sidebarOpenBtn");
    if (s.classList.contains("hidden")) {
        s.classList.remove("hidden"); m.classList.remove("full"); b.style.display="none";
    } else {
        s.classList.add("hidden"); m.classList.add("full"); b.style.display="block";
    }
}

// ── On load ───────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    const path = window.location.pathname;
    if (path === "/dashboard") loadDashboard();
    else if (path === "/history") loadHistoryTable();
});

const IS_ADMIN = (window.USER_ROLE === "admin");

// ── All history records (for filtering) ──────────────
let _allRecords = [];


// ══════════════════════════════════════════════════════
//  DASHBOARD
// ══════════════════════════════════════════════════════

async function loadDashboard() {
    try {
        const [statsRes, histRes] = await Promise.all([
            fetch("/api/stats"),
            fetch("/api/history?limit=500"),
        ]);
        const statsData = await statsRes.json();
        const histData  = await histRes.json();

        if (statsData.success) {
            const s = statsData.stats;
            setEl("statTotal",   s.total);
            setEl("statDefects", s.defect_count);
            setEl("statRate",    s.defect_pct + "%");
            setEl("statConf",    s.avg_confidence + "%");
            renderBarChart("severityChart", s.severity_counts, {
                High:"#ff4444",Medium:"#ff8800",Low:"#ffcc00",None:"#00cc66",Uncertain:"#8888ff"
            });
            renderBarChart("actionChart", s.action_counts, {
                REPLACE:"#ff4444",INSPECT:"#ff8800",MONITOR:"#ffcc00",CLEAR:"#00cc66",RECHECK:"#8888ff"
            });
        }

        // ★ Step 5: Line chart
        if (histData.success && histData.records.length > 0) {
            renderTrendChart(histData.records);
        }

    } catch (e) { console.error("Dashboard error:", e); }
}

// ── Bar chart ─────────────────────────────────────────
function renderBarChart(containerId, counts, colorMap) {
    const container = document.getElementById(containerId);
    if (!container) return;
    const entries = Object.entries(counts);
    if (!entries.length) {
        container.innerHTML = `<div style="color:var(--text-dim);font-size:0.78rem;
            font-family:var(--font-mono);">No data yet</div>`; return;
    }
    const maxVal = Math.max(...entries.map(([,v]) => v));
    container.innerHTML = entries.map(([label, count]) => {
        const pct   = maxVal > 0 ? (count/maxVal*100).toFixed(1) : 0;
        const color = colorMap[label] || "#7c7cff";
        return `<div class="chart-bar-row">
            <span class="chart-bar-label">${label}</span>
            <div class="chart-bar-track">
                <div class="chart-bar-fill" style="width:${pct}%;background:${color};"></div>
            </div>
            <span class="chart-bar-val">${count}</span>
        </div>`;
    }).join("");
}

// ── ★ Step 5: Line chart — defects over time ──────────
function renderTrendChart(records) {
    const canvas = document.getElementById("trendChart");
    if (!canvas) return;

    // Group by date
    const byDate = {};
    records.forEach(r => {
        const date = (r.timestamp || "").split(" ")[0];
        if (!date) return;
        if (!byDate[date]) byDate[date] = { total:0, defects:0 };
        byDate[date].total++;
        if (r.prediction === "Defect") byDate[date].defects++;
    });

    const labels  = Object.keys(byDate).sort();
    const totals  = labels.map(d => byDate[d].total);
    const defects = labels.map(d => byDate[d].defects);

    const ctx  = canvas.getContext("2d");
    const w    = canvas.offsetWidth  || 600;
    const h    = 200;
    canvas.width  = w;
    canvas.height = h;

    const pad   = { top:20, right:20, bottom:40, left:40 };
    const cw    = w - pad.left - pad.right;
    const ch    = h - pad.top  - pad.bottom;
    const maxV  = Math.max(...totals, 1);
    const step  = labels.length > 1 ? cw / (labels.length-1) : cw;

    ctx.clearRect(0, 0, w, h);

    // Grid lines
    ctx.strokeStyle = "#16162e";
    ctx.lineWidth   = 1;
    for (let i = 0; i <= 4; i++) {
        const y = pad.top + ch - (i/4)*ch;
        ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left+cw, y); ctx.stroke();
        ctx.fillStyle = "#33334a"; ctx.font = "10px IBM Plex Mono";
        ctx.fillText(Math.round(maxV*i/4), 4, y+4);
    }

    // X labels
    ctx.fillStyle = "#33334a"; ctx.font = "9px IBM Plex Mono"; ctx.textAlign = "center";
    labels.forEach((lbl, i) => {
        const x = pad.left + i*step;
        const short = lbl.slice(5); // MM-DD
        ctx.fillText(short, x, h - 8);
    });

    // Draw lines
    function drawLine(data, color, fill) {
        if (data.length < 2) return;
        const pts = data.map((v,i) => ({
            x: pad.left + i*step,
            y: pad.top  + ch - (v/maxV)*ch,
        }));

        // Fill area
        if (fill) {
            ctx.beginPath();
            ctx.moveTo(pts[0].x, pad.top+ch);
            pts.forEach(p => ctx.lineTo(p.x, p.y));
            ctx.lineTo(pts[pts.length-1].x, pad.top+ch);
            ctx.closePath();
            ctx.fillStyle = fill;
            ctx.fill();
        }

        // Line
        ctx.beginPath();
        ctx.strokeStyle = color; ctx.lineWidth = 2;
        pts.forEach((p,i) => i===0 ? ctx.moveTo(p.x,p.y) : ctx.lineTo(p.x,p.y));
        ctx.stroke();

        // Dots
        pts.forEach(p => {
            ctx.beginPath();
            ctx.arc(p.x, p.y, 3, 0, Math.PI*2);
            ctx.fillStyle = color; ctx.fill();
        });
    }

    drawLine(totals,  "#7c7cff", "rgba(124,124,255,0.08)");
    drawLine(defects, "#ff5566", "rgba(255,85,102,0.08)");

    // Legend
    ctx.font = "10px IBM Plex Mono"; ctx.textAlign = "left";
    [["#7c7cff","Total"], ["#ff5566","Defects"]].forEach(([c,l],i) => {
        ctx.fillStyle = c;
        ctx.fillRect(pad.left + i*90, 6, 10, 10);
        ctx.fillStyle = "#9090b8";
        ctx.fillText(l, pad.left + i*90 + 14, 15);
    });
}


// ══════════════════════════════════════════════════════
//  HISTORY TABLE
// ══════════════════════════════════════════════════════

async function loadHistoryTable() {
    try {
        const res  = await fetch("/api/history?limit=500");
        const data = await res.json();
        const count = document.getElementById("historyCount");

        if (!data.success || !data.records.length) {
            _allRecords = [];
            renderTable([]);
            if (count) count.textContent = "0 records";
            return;
        }

        _allRecords = data.records;
        if (count) count.textContent =
            `${data.records.length} RECORDS (NEWEST FIRST)`;
        renderTable(_allRecords);

    } catch (e) { console.error("History error:", e); }
}

const SEV_TAG = {
    High:"tag-high",Medium:"tag-medium",Low:"tag-low",
    None:"tag-none",Uncertain:"tag-uncertain",
};

function renderTable(records) {
    const tbody    = document.getElementById("histTableBody");
    const filterCt = document.getElementById("filterCount");
    if (filterCt) filterCt.textContent = `${records.length} shown`;

    if (!records.length) {
        const cols = IS_ADMIN ? 8 : 7;
        tbody.innerHTML = `<tr><td colspan="${cols}"
            style="text-align:center;color:var(--text-dim);padding:2rem;
            font-family:var(--font-mono);">No records match your filter.</td></tr>`;
        return;
    }

    tbody.innerHTML = records.map(r => {
        const predTag = r.prediction==="Defect" ? "tag-defect" : "tag-nodefect";
        const sevTag  = SEV_TAG[r.severity] || "";
        const userCell = IS_ADMIN
            ? `<td style="color:#7c7cff;">${r.username||"—"}</td>` : "";
        return `<tr>
            <td>${r.timestamp}</td>
            ${userCell}
            <td>${r.image_name}</td>
            <td class="${predTag}">${r.prediction}</td>
            <td>${r.confidence}%</td>
            <td class="${sevTag}">${r.severity}</td>
            <td>${r.action}</td>
            <td style="max-width:200px;white-space:nowrap;
                overflow:hidden;text-overflow:ellipsis;">${r.recommendation}</td>
        </tr>`;
    }).join("");
}


// ══════════════════════════════════════════════════════
//  ★ STEP 4 — FILTER LOGIC
// ══════════════════════════════════════════════════════

function applyFilters() {
    const search     = (document.getElementById("filterSearch")?.value || "").toLowerCase();
    const prediction = document.getElementById("filterPrediction")?.value || "";
    const severity   = document.getElementById("filterSeverity")?.value   || "";
    const action     = document.getElementById("filterAction")?.value      || "";

    const filtered = _allRecords.filter(r => {
        if (search     && !r.image_name.toLowerCase().includes(search)) return false;
        if (prediction && r.prediction !== prediction)                   return false;
        if (severity   && r.severity   !== severity)                     return false;
        if (action     && r.action     !== action)                       return false;
        return true;
    });

    renderTable(filtered);
}

function clearFilters() {
    const ids = ["filterSearch","filterPrediction","filterSeverity","filterAction"];
    ids.forEach(id => {
        const el = document.getElementById(id);
        if (el) el.value = "";
    });
    renderTable(_allRecords);
}


// ══════════════════════════════════════════════════════
//  SHARED ACTIONS
// ══════════════════════════════════════════════════════

async function clearHistory() {
    if (!confirm("Clear ALL history? This cannot be undone.")) return;
    try {
        const res  = await fetch("/api/clear-history", { method:"POST" });
        const data = await res.json();
        if (data.success) { showToast("History cleared.", "success"); location.reload(); }
    } catch (e) { showToast("Error: "+e.message, "error"); }
}

async function exportCSV() {
    try {
        const res  = await fetch("/api/history?limit=10000");
        const data = await res.json();
        if (!data.success || !data.records.length) {
            showToast("No history to export.", "warning"); return;
        }
        const headers = Object.keys(data.records[0]);
        const rows    = data.records.map(r =>
            headers.map(h => `"${(r[h]||"").toString().replace(/"/g,'""')}"`).join(","));
        const csv  = [headers.join(","), ...rows].join("\n");
        const blob = new Blob([csv], { type:"text/csv" });
        const url  = URL.createObjectURL(blob);
        const a    = document.createElement("a");
        a.href = url; a.download = "el_defect_history.csv"; a.click();
        URL.revokeObjectURL(url);
        showToast("CSV exported!", "success");
    } catch (e) { showToast("Export error: "+e.message, "error"); }
}

// Toast (reused from app.js pattern)
function showToast(message, type="info", duration=3000) {
    let c = document.getElementById("toastContainer");
    if (!c) {
        c = document.createElement("div"); c.id="toastContainer";
        c.style.cssText="position:fixed;bottom:1.5rem;right:1.5rem;z-index:9999;display:flex;flex-direction:column;gap:0.5rem;align-items:flex-end;";
        document.body.appendChild(c);
    }
    if (!document.getElementById("toastStyle")) {
        const s = document.createElement("style"); s.id="toastStyle";
        s.textContent="@keyframes slideIn{from{opacity:0;transform:translateX(20px)}to{opacity:1;transform:translateX(0)}}@keyframes slideOut{from{opacity:1}to{opacity:0;transform:translateX(20px)}}";
        document.head.appendChild(s);
    }
    const colors = { success:{bg:"#0a1a0a",border:"#1a5a1a",accent:"#00cc66",icon:"✅"}, error:{bg:"#1a0808",border:"#5a1a1a",accent:"#ff4444",icon:"❌"}, warning:{bg:"#1a1200",border:"#3a2800",accent:"#ffaa00",icon:"⚠️"}, info:{bg:"#0a0a1a",border:"#2a2a5a",accent:"#7c7cff",icon:"ℹ️"} };
    const cl = colors[type]||colors.info;
    const div = document.createElement("div");
    div.style.cssText=`background:${cl.bg};border:1px solid ${cl.border};border-left:3px solid ${cl.accent};border-radius:0 8px 8px 0;padding:0.65rem 1rem;font-size:0.75rem;font-family:'IBM Plex Mono',monospace;color:#c8c8e0;max-width:300px;box-shadow:0 4px 20px rgba(0,0,0,0.4);animation:slideIn 0.3s ease;display:flex;align-items:center;gap:0.5rem;cursor:pointer;`;
    div.innerHTML=`<span>${cl.icon}</span><span>${message}</span>`;
    div.onclick=()=>div.remove();
    c.appendChild(div);
    setTimeout(()=>{div.style.animation="slideOut 0.3s ease";setTimeout(()=>div.remove(),300);},duration);
}

function setEl(id, val) { const e=document.getElementById(id); if(e) e.textContent=val; }
