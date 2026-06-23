/* ═══════════════════════════════════════════════════════
   app.js — Main Analyze Page (Steps 2,3,6 integrated)
   ★ Step 2: Auto-select random image from dataset
   ★ Step 3: PDF report download
   ★ Step 6: Image zoom on heatmap click
   ★ Step 7: Toast notifications instead of alerts
   ═══════════════════════════════════════════════════════ */

// ── State ────────────────────────────────────────────
let currentFile     = null;
let lastResult      = null;
let lastOriginalB64 = null;
let lastHeatmapB64  = null;
let lastImageName   = "image.png";
let queuedCellFiles = [];
let panelIdReserved = false;
let currentIsPanelGrid = false;

// ── On load ──────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    loadModelInfo();
    injectToastContainer();
    injectZoomModal();
    injectProgressBar();
    loadNextPanelId();
});


// ══════════════════════════════════════════════════════
//  STEP 7 — TOAST NOTIFICATIONS
// ══════════════════════════════════════════════════════

function injectToastContainer() {
    const div = document.createElement("div");
    div.id = "toastContainer";
    div.style.cssText = `
        position:fixed; bottom:1.5rem; right:1.5rem;
        z-index:9999; display:flex; flex-direction:column;
        gap:0.5rem; align-items:flex-end;`;
    document.body.appendChild(div);
}

function showToast(message, type = "info", duration = 3500) {
    const colors = {
        success : { bg:"#0a1a0a", border:"#1a5a1a", accent:"#00cc66", icon:"✅" },
        error   : { bg:"#1a0808", border:"#5a1a1a", accent:"#ff4444", icon:"❌" },
        warning : { bg:"#1a1200", border:"#3a2800", accent:"#ffaa00", icon:"⚠️" },
        info    : { bg:"#0a0a1a", border:"#2a2a5a", accent:"#7c7cff", icon:"ℹ️" },
    };
    const c   = colors[type] || colors.info;
    const div = document.createElement("div");
    div.style.cssText = `
        background:${c.bg}; border:1px solid ${c.border};
        border-left:3px solid ${c.accent}; border-radius:0 8px 8px 0;
        padding:0.7rem 1rem; font-size:0.78rem;
        font-family:'IBM Plex Mono',monospace; color:#c8c8e0;
        max-width:320px; box-shadow:0 4px 20px rgba(0,0,0,0.4);
        animation:slideIn 0.3s ease; display:flex; align-items:center; gap:0.5rem;
        cursor:pointer;`;
    div.innerHTML = `<span>${c.icon}</span><span>${message}</span>`;
    div.onclick   = () => div.remove();

    // Inject slide-in keyframe once
    if (!document.getElementById("toastStyle")) {
        const s = document.createElement("style");
        s.id = "toastStyle";
        s.textContent = `
            @keyframes slideIn { from{opacity:0;transform:translateX(20px)} to{opacity:1;transform:translateX(0)} }
            @keyframes slideOut { from{opacity:1;transform:translateX(0)} to{opacity:0;transform:translateX(20px)} }`;
        document.head.appendChild(s);
    }

    document.getElementById("toastContainer").appendChild(div);
    setTimeout(() => {
        div.style.animation = "slideOut 0.3s ease";
        setTimeout(() => div.remove(), 300);
    }, duration);
}


// ══════════════════════════════════════════════════════
//  STEP 3 — ANIMATED PROGRESS BAR
// ══════════════════════════════════════════════════════

function injectProgressBar() {
    const style = document.createElement("style");
    style.textContent = `
        .progress-bar-anim {
            position:fixed; top:0; left:0; height:3px; width:0%;
            background:linear-gradient(90deg,#7c7cff,#ff6b8a);
            z-index:9998; transition:width 0.3s ease;
            box-shadow:0 0 8px rgba(124,124,255,0.6);
        }`;
    document.head.appendChild(style);
    const bar = document.createElement("div");
    bar.id = "topProgressBar";
    bar.className = "progress-bar-anim";
    document.body.appendChild(bar);
}

function setProgress(pct) {
    const bar = document.getElementById("topProgressBar");
    if (bar) bar.style.width = pct + "%";
}


// ══════════════════════════════════════════════════════
//  STEP 6 — IMAGE ZOOM MODAL
// ══════════════════════════════════════════════════════

function injectZoomModal() {
    const modal = document.createElement("div");
    modal.id = "zoomModal";
    modal.style.cssText = `
        display:none; position:fixed; inset:0; z-index:9000;
        background:rgba(0,0,0,0.85); align-items:center; justify-content:center;
        cursor:zoom-out; backdrop-filter:blur(4px);`;
    modal.innerHTML = `
        <div style="position:relative;max-width:90vw;max-height:90vh;">
            <img id="zoomImg" style="max-width:90vw;max-height:90vh;
                border-radius:10px;box-shadow:0 20px 60px rgba(0,0,0,0.6);" src="" alt="Zoom">
            <div style="position:absolute;top:-2rem;right:0;font-size:0.72rem;
                color:#7070a0;font-family:'IBM Plex Mono',monospace;">
                Click anywhere to close
            </div>
        </div>`;
    modal.onclick = () => modal.style.display = "none";
    document.body.appendChild(modal);
}

function openZoom(src) {
    const modal = document.getElementById("zoomModal");
    document.getElementById("zoomImg").src = src;
    modal.style.display = "flex";
}


// ══════════════════════════════════════════════════════
//  MODEL INFO
// ══════════════════════════════════════════════════════

async function loadModelInfo() {
    try {
        const res  = await fetch("/api/model-info");
        const data = await res.json();
        if (!data.success) return;
        setEl("infoBackbone", data.backbone);
        setEl("infoClasses",  data.classes.join(" · "));
        setEl("infoInput",    `${data.img_size} × ${data.img_size} px`);
        setEl("infoAcc",      `${data.best_acc}%`);
        setEl("infoDevice",   data.device);
        const badge = document.getElementById("deviceBadge");
        if (badge) badge.textContent = `${data.backbone} · ${data.device} · ${data.img_size}px`;
    } catch (e) { console.warn("Model info error:", e); }
}


// ══════════════════════════════════════════════════════
//  SIDEBAR TOGGLE
// ══════════════════════════════════════════════════════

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


// ══════════════════════════════════════════════════════
//  FILE HANDLING
// ══════════════════════════════════════════════════════

function handleDragOver(e)  { e.preventDefault(); document.getElementById("uploadZone").classList.add("dragover"); }
function handleDragLeave(e) { document.getElementById("uploadZone").classList.remove("dragover"); }
function handleDrop(e) {
    e.preventDefault();
    document.getElementById("uploadZone").classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file) setFile(file);
}
function handleFileSelect(e) { const f = e.target.files[0]; if (f) setFile(f); }

function setFile(file, isPanelGrid = false) {
    const allowed = ["image/png","image/jpeg","image/jpg"];
    if (!allowed.includes(file.type)) {
        showToast("Please upload a PNG or JPG image.", "warning"); return;
    }
    currentFile   = file;
    currentIsPanelGrid = isPanelGrid;
    lastImageName = file.name;
    window.lastImageName = file.name;

    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById("imgPreview").src = e.target.result;
    };
    reader.readAsDataURL(file);

    document.getElementById("imgName").textContent       = file.name;
    document.getElementById("uploadZone").style.display  = "none";
    document.getElementById("imgPreviewWrap").style.display = "flex";
    document.getElementById("analyzeBtn").style.display  = "block";
    document.getElementById("emptyState").style.display  = "none";
    document.getElementById("resultsWrap").style.display   = "none";
    document.getElementById("heatmapSection").style.display = "none";
    const cellMap = document.getElementById("cellMapSection");
    if (cellMap) cellMap.style.display = "none";
    const structuredMaps = document.getElementById("structuredMapsSection");
    if (structuredMaps) structuredMaps.style.display = "none";
    const structuredMetrics = document.getElementById("structuredMetrics");
    if (structuredMetrics) structuredMetrics.style.display = "none";
    const cellMapBtn = document.getElementById("cellMapBtn");
    if (cellMapBtn) cellMapBtn.style.display = isPanelGrid ? "inline-block" : "none";
    const composeStatus = document.getElementById("composeStatus");
    if (composeStatus && !file.name.startsWith("panel_grid_")) {
        composeStatus.style.display = "none";
        composeStatus.textContent = "";
    }
}

function resetImage() {
    currentFile = null; lastResult = null;
    currentIsPanelGrid = false;
    queuedCellFiles = [];
    document.getElementById("fileInput").value           = "";
    const cellFilesInput = document.getElementById("cellFilesInput");
    if (cellFilesInput) cellFilesInput.value = "";
    const cellFolderInput = document.getElementById("cellFolderInput");
    if (cellFolderInput) cellFolderInput.value = "";
    document.getElementById("uploadZone").style.display  = "block";
    document.getElementById("imgPreviewWrap").style.display = "none";
    document.getElementById("analyzeBtn").style.display  = "none";
    document.getElementById("emptyState").style.display  = "block";
    document.getElementById("resultsWrap").style.display   = "none";
    document.getElementById("heatmapSection").style.display = "none";
    const cellMap = document.getElementById("cellMapSection");
    if (cellMap) cellMap.style.display = "none";
    const structuredMaps = document.getElementById("structuredMapsSection");
    if (structuredMaps) structuredMaps.style.display = "none";
    const structuredMetrics = document.getElementById("structuredMetrics");
    if (structuredMetrics) structuredMetrics.style.display = "none";
    const cellMapBtn = document.getElementById("cellMapBtn");
    if (cellMapBtn) cellMapBtn.style.display = "none";
    const composeStatus = document.getElementById("composeStatus");
    if (composeStatus) {
        composeStatus.style.display = "none";
        composeStatus.textContent = "";
    }
    document.getElementById("saveMsg").textContent = "";
    setProgress(0);
    showToast("Image reset.", "info", 2000);
}


// ══════════════════════════════════════════════════════
//  BUILD ONE PANEL IMAGE FROM MANY CELL IMAGES
// ══════════════════════════════════════════════════════

async function handleCellFilesSelect(e) {
    const files = Array.from(e.target.files || []).filter(file =>
        ["image/png","image/jpeg","image/jpg"].includes(file.type)
    );
    if (!files.length) return;

    const rows = parseInt(document.getElementById("cellRows").value || "2", 10);
    const cols = parseInt(document.getElementById("cellCols").value || "2", 10);
    const resize = document.getElementById("cellResize").value || "true";
    const needed = rows * cols;

    if (rows < 1 || cols < 1 || needed > 144) {
        showToast("Use a valid grid before building the panel.", "warning");
        return;
    }

    addFilesToCellQueue(files);
    e.target.value = "";

    if (queuedCellFiles.length >= needed) {
        showToast(`${queuedCellFiles.length}/${needed} cells ready. Click Create Grid.`, "success", 4500);
    } else {
        showToast(`Added ${files.length} cell image(s). Need ${needed - queuedCellFiles.length} more.`, "info", 3500);
    }
}

async function createGridFromQueuedCells() {
    const rows = parseInt(document.getElementById("cellRows").value || "2", 10);
    const cols = parseInt(document.getElementById("cellCols").value || "2", 10);
    const resize = document.getElementById("cellResize").value || "true";
    const needed = rows * cols;

    if (rows < 1 || cols < 1 || needed > 144) {
        showToast("Use a valid grid before building the panel.", "warning");
        return;
    }
    if (queuedCellFiles.length < needed) {
        updateCellQueueStatus();
        showToast(`Need ${needed} cells for ${rows}×${cols}. Added ${queuedCellFiles.length}.`, "warning", 6000);
        return;
    }
    if (queuedCellFiles.length > needed) {
        showToast(`Using first ${needed} queued cells for the ${rows}×${cols} grid.`, "warning", 4500);
    }

    try {
        setProgress(20);
        await reservePanelId();
        showToast(`Building one panel image from ${needed} cells ...`, "info", 3000);
        const panelFile = await composePanelFromCells(queuedCellFiles.slice(0, needed), rows, cols, resize === "true");
        setProgress(80);
        setFile(panelFile, true);

        const status = document.getElementById("composeStatus");
        if (status) {
            status.textContent = `Built ${panelFile.name} from ${needed}/${needed} cells · row-major grid`;
            status.style.display = "block";
        }
        queuedCellFiles = queuedCellFiles.slice(needed);

        showToast("Panel image built. Click Analyze Image to use the normal flow.", "success", 4500);
        setTimeout(() => setProgress(0), 600);
    } catch (err) {
        showToast("Panel build failed: " + err.message, "error");
        setProgress(0);
    }
}

async function loadNextPanelId() {
    try {
        const res = await fetch("/api/panel-id/next");
        const data = await res.json();
        if (!data.success) return;
        setPanelIds(data.panel_id, data.string_id);
        panelIdReserved = false;
    } catch (e) {
        console.warn("Panel ID load error:", e);
        setPanelIds("Panel_001", "String_001");
    }
}

async function reservePanelId() {
    if (panelIdReserved) return;
    const res = await fetch("/api/panel-id/reserve", { method:"POST" });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || "Could not reserve panel ID");
    setPanelIds(data.panel_id, data.string_id);
    panelIdReserved = true;
}

function setPanelIds(panelId, stringId) {
    const panelEl = document.getElementById("panelId");
    const stringEl = document.getElementById("stringId");
    if (panelEl) panelEl.value = panelId;
    if (stringEl) stringEl.value = stringId;
}

function addFilesToCellQueue(files) {
    const existing = new Set(queuedCellFiles.map(fileKey));
    let added = 0;
    files.forEach(file => {
        const key = fileKey(file);
        if (!existing.has(key)) {
            queuedCellFiles.push(file);
            existing.add(key);
            added++;
        }
    });
    updateCellQueueStatus();
    if (added < files.length) {
        showToast(`${files.length - added} duplicate cell image(s) skipped.`, "info", 2500);
    }
}

function fileKey(file) {
    return `${file.webkitRelativePath || file.name}:${file.size}:${file.lastModified}`;
}

function updateCellQueueStatus() {
    const rows = parseInt(document.getElementById("cellRows").value || "2", 10);
    const cols = parseInt(document.getElementById("cellCols").value || "2", 10);
    const needed = rows * cols;
    const status = document.getElementById("composeStatus");
    if (!status) return;
    const remaining = Math.max(needed - queuedCellFiles.length, 0);
    status.textContent = remaining
        ? `Added ${queuedCellFiles.length}/${needed} cells. Add ${remaining} more, then click Create Grid.`
        : `Added ${queuedCellFiles.length}/${needed} cells. Click Create Grid.`;
    status.style.display = "block";
}

function loadImageFromFile(file) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        const url = URL.createObjectURL(file);
        img.onload = () => {
            URL.revokeObjectURL(url);
            resolve(img);
        };
        img.onerror = () => {
            URL.revokeObjectURL(url);
            reject(new Error(`Could not load ${file.name}`));
        };
        img.src = url;
    });
}

async function composePanelFromCells(files, rows, cols, fixedResize) {
    const sortedFiles = [...files].sort((a, b) => {
        const left = a.webkitRelativePath || a.name;
        const right = b.webkitRelativePath || b.name;
        return left.localeCompare(right, undefined, { numeric:true });
    });
    const loaded = await Promise.all(sortedFiles.map(loadImageFromFile));
    if (!loaded.length) throw new Error("No valid cell images selected.");

    const first = loaded[0];
    const canvas = document.createElement("canvas");
    if (fixedResize) {
        canvas.width = 600;
        canvas.height = 1000;
    } else {
        canvas.width = first.naturalWidth * cols;
        canvas.height = first.naturalHeight * rows;
    }

    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#050816";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const cellW = canvas.width / cols;
    const cellH = canvas.height / rows;
    loaded.forEach((img, index) => {
        const row = Math.floor(index / cols);
        const col = index % cols;
        if (row >= rows) return;
        ctx.drawImage(img, col * cellW, row * cellH, cellW, cellH);
    });
    const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    if (!blob) throw new Error("Could not create panel image.");
    const stamp = new Date().toISOString().replace(/[-:.TZ]/g, "").slice(0, 14);
    return new File([blob], `panel_grid_${rows}x${cols}_${stamp}.png`, { type:"image/png" });
}

function drawCellLabels(ctx, rows, cols, cellW, cellH) {
    ctx.save();
    ctx.textBaseline = "top";
    const fontSize = Math.max(11, Math.min(20, Math.floor(Math.min(cellW, cellH) * 0.12)));
    ctx.font = `700 ${fontSize}px JetBrains Mono, monospace`;

    for (let row = 0; row < rows; row++) {
        for (let col = 0; col < cols; col++) {
            const label = `R${row + 1}C${col + 1}`;
            const x = col * cellW;
            const y = row * cellH;
            const pad = Math.max(4, Math.floor(fontSize * 0.35));
            const metrics = ctx.measureText(label);
            const boxW = metrics.width + pad * 2;
            const boxH = fontSize + pad * 1.8;

            ctx.fillStyle = "rgba(0,0,0,0.68)";
            ctx.fillRect(x + pad, y + pad, boxW, boxH);
            ctx.strokeStyle = "rgba(56,189,248,0.9)";
            ctx.lineWidth = 1;
            ctx.strokeRect(x + pad, y + pad, boxW, boxH);
            ctx.fillStyle = "#e0f2fe";
            ctx.fillText(label, x + pad * 2, y + pad * 1.6);
        }
    }
    ctx.restore();
}


// ══════════════════════════════════════════════════════
//  STEP 2 — AUTO-SELECT RANDOM IMAGE
// ══════════════════════════════════════════════════════

async function pickRandomImage() {
    const btn = document.getElementById("randomBtn");
    if (btn) { btn.disabled = true; btn.textContent = "Loading..."; }
    showToast("Selecting random EL image ...", "info", 2000);

    try {
        const res  = await fetch("/api/random-image");
        const data = await res.json();

        if (!data.success) {
            showToast("Could not load random image: " + data.error, "error"); return;
        }

        // Convert base64 back to File object
        const byteStr  = atob(data.image_b64);
        const arr      = new Uint8Array(byteStr.length);
        for (let i = 0; i < byteStr.length; i++) arr[i] = byteStr.charCodeAt(i);
        const blob     = new Blob([arr], { type: "image/png" });
        const file     = new File([blob], data.filename, { type: "image/png" });

        setFile(file);
        showToast(`Selected: ${data.filename} (${data.subfolder})`, "success", 3000);

    } catch (e) {
        showToast("Network error: " + e.message, "error");
    } finally {
        if (btn) { btn.disabled = false; btn.textContent = "🎲 Random Image"; }
    }
}


// ══════════════════════════════════════════════════════
//  ANALYZE
// ══════════════════════════════════════════════════════

async function analyzeImage() {
    if (!currentFile) return;

    document.getElementById("analyzeBtn").style.display   = "none";
    document.getElementById("spinnerWrap").style.display  = "block";
    document.getElementById("resultsWrap").style.display  = "none";
    document.getElementById("heatmapSection").style.display = "none";
    document.getElementById("saveMsg").textContent = "";
    setProgress(20);

    try {
        await reservePanelId();
        const formData = new FormData();
        formData.append("image", currentFile);
        const rows = parseInt(document.getElementById("cellRows").value || "0", 10);
        const cols = parseInt(document.getElementById("cellCols").value || "0", 10);
        const useGrid = currentIsPanelGrid && rows > 0 && cols > 0 && rows * cols <= 144;
        formData.append("is_panel_grid", useGrid ? "true" : "false");
        formData.append("rows", useGrid ? String(rows) : "0");
        formData.append("cols", useGrid ? String(cols) : "0");
        formData.append("panel_id", document.getElementById("panelId").value || "");
        formData.append("string_id", document.getElementById("stringId").value || "");
        setProgress(40);

        const res  = await fetch("/api/analyze", { method:"POST", body:formData });
        setProgress(80);
        const data = await res.json();

        if (!data.success) {
            showToast("Analysis failed: " + (data.error||"Unknown error"), "error");
            document.getElementById("spinnerWrap").style.display = "none";
            document.getElementById("analyzeBtn").style.display  = "block";
            setProgress(0); return;
        }

        lastResult      = data;
        lastOriginalB64 = data.original_b64;
        lastHeatmapB64  = data.heatmap_b64;
        setProgress(100);

        renderResults(data);
        showToast(`Analysis complete: ${data.prediction} (${data.confidence})`, "success");
        setTimeout(() => setProgress(0), 600);

    } catch (e) {
        showToast("Network error: " + e.message, "error");
        document.getElementById("spinnerWrap").style.display = "none";
        document.getElementById("analyzeBtn").style.display  = "block";
        setProgress(0);
    }
}


// ══════════════════════════════════════════════════════
//  RENDER RESULTS
// ══════════════════════════════════════════════════════

function renderResults(data) {
    document.getElementById("spinnerWrap").style.display  = "none";
    document.getElementById("analyzeBtn").style.display   = "block";
    document.getElementById("resultsWrap").style.display  = "block";
    document.getElementById("heatmapSection").style.display = "block";

    const color = data.color_hex;

    // Quality warnings
    const warnWrap = document.getElementById("qualityWarnings");
    warnWrap.innerHTML = "";
    if (data.quality && data.quality.warnings) {
        data.quality.warnings.forEach(w => {
            const div = document.createElement("div");
            div.className = "quality-warn"; div.textContent = w;
            warnWrap.appendChild(div);
            showToast(w, "warning", 5000);
        });
    }

    // Prediction
    const predBlock = document.getElementById("predBlock");
    predBlock.className = "pred-block " + (data.is_defect ? "pred-defect" : "pred-nodefect");
    document.getElementById("predIcon").textContent  = data.is_defect ? "⚠" : "✓";
    document.getElementById("predLabel").textContent = data.prediction;
    document.getElementById("predLabel").style.color = color;

    // Metrics
    document.getElementById("metricConf").textContent = data.confidence;
    document.getElementById("metricConf").style.color  = color;
    document.getElementById("metricSev").textContent   = `${data.severity_emoji} ${data.severity}`;
    document.getElementById("metricSev").style.color   = color;
    const hasGridMetrics = Boolean(data.defect_type_map_b64 && data.crack_size_map_b64);
    const structuredMetrics = document.getElementById("structuredMetrics");
    if (structuredMetrics) structuredMetrics.style.display = hasGridMetrics ? "grid" : "none";
    const cellMapBtn = document.getElementById("cellMapBtn");
    if (cellMapBtn) cellMapBtn.style.display = currentIsPanelGrid ? "inline-block" : "none";
    if (hasGridMetrics) {
        setEl("metricCells", data.defective_cell_count ?? "0");
        setEl("metricLoss", data.power_loss || "0.00%");
        setEl("metricType", data.defect_type || "None");
        setEl("metricSize", data.crack_size || "None");
    }

    // Progress bar
    const pct = (data.confidence_raw * 100).toFixed(1);
    document.getElementById("progFill").style.width      = `${pct}%`;
    document.getElementById("progFill").style.background = color;

    // Recommendation
    const actionIcons = { REPLACE:"🔴",INSPECT:"🟠",MONITOR:"🟡",CLEAR:"🟢",RECHECK:"🔵" };
    const icon = actionIcons[data.action] || "⚪";
    document.getElementById("recoStrip").innerHTML =
        `${icon} <b style="color:#9090b8">${data.action}</b> — ${data.recommendation}`;

    // Score bars
    const scoreBars = document.getElementById("scoreBars");
    scoreBars.innerHTML = "";
    Object.entries(data.all_scores).forEach(([cls, score]) => {
        const clsColor = cls === "Defect" ? "#ff5566" : "#33dd88";
        const pct      = parseFloat(score);
        scoreBars.innerHTML += `
        <div class="score-row">
            <span class="score-cls">${cls}</span>
            <div class="score-bar-bg">
                <div class="score-bar-fill" style="width:${pct}%;background:${clsColor};"></div>
            </div>
            <span class="score-val">${score}</span>
        </div>`;
    });

    const cellIdCard = document.getElementById("cellIdCard");
    if (cellIdCard) {
        if (data.cell_hotspots && data.cell_hotspots.length) {
            document.getElementById("cellIdMain").textContent =
                data.cell_hotspots.map(cell => cell.full_id).join(" | ");
            document.getElementById("cellIdSub").textContent =
                `${data.cell_hotspots.length} defective cell(s) found by per-cell classification.`;
            cellIdCard.style.display = "block";
        } else if (data.cell_hotspot) {
            const hotspot = data.cell_hotspot;
            document.getElementById("cellIdMain").textContent = hotspot.full_id;
            document.getElementById("cellIdSub").textContent =
                `No per-cell defect confirmed; strongest Grad-CAM attention is ${hotspot.name}.`;
            cellIdCard.style.display = "block";
        } else {
            cellIdCard.style.display = "none";
        }
    }

    // Analyzed by
    const el = document.getElementById("analyzedBy");
    if (el) el.textContent = data.analyzed_by || "";

    // ── Step 6: Grad-CAM images with zoom ────────────
    const origImg = document.getElementById("origImg");
    const camImg  = document.getElementById("camImg");
    origImg.src   = `data:image/png;base64,${data.original_b64}`;
    camImg.src    = `data:image/png;base64,${data.heatmap_b64}`;

    // Make images zoomable
    origImg.style.cursor = "zoom-in";
    camImg.style.cursor  = "zoom-in";
    origImg.onclick = () => openZoom(origImg.src);
    camImg.onclick  = () => openZoom(camImg.src);
    origImg.title   = "Click to zoom";
    camImg.title    = "Click to zoom";

    renderStructuredMaps(data);
}


// ══════════════════════════════════════════════════════
//  PANEL CELL MAP
// ══════════════════════════════════════════════════════

async function analyzePanelCells() {
    if (!currentFile) {
        showToast("Upload a full solar panel image first.", "warning");
        return;
    }

    const rows = parseInt(document.getElementById("cellRows").value || "2", 10);
    const cols = parseInt(document.getElementById("cellCols").value || "2", 10);
    const method = document.getElementById("cellMethod").value || "grid";
    const resize = document.getElementById("cellResize").value || "true";

    if (rows < 1 || cols < 1 || rows * cols > 144) {
        showToast("Use a valid grid. Keep total cells under 144.", "warning");
        return;
    }

    showToast(`Splitting panel into ${rows}×${cols} cells ...`, "info", 2500);
    setProgress(25);

    try {
        const formData = new FormData();
        formData.append("image", currentFile);
        formData.append("rows", rows);
        formData.append("cols", cols);
        formData.append("method", method);
        formData.append("resize_before_split", resize);

        const res = await fetch("/api/panel-cells", { method:"POST", body:formData });
        const data = await res.json();
        setProgress(85);

        if (!data.success) {
            showToast("Cell map failed: " + (data.error || "Unknown error"), "error");
            setProgress(0);
            return;
        }

        renderCellMap(data);
        setProgress(100);
        showToast(`Cell map complete: ${data.defect_count} defective cells`, "success");
        setTimeout(() => setProgress(0), 600);
    } catch (e) {
        showToast("Cell map error: " + e.message, "error");
        setProgress(0);
    }
}

function renderCellMap(data) {
    const section = document.getElementById("cellMapSection");
    const img = document.getElementById("cellMapImg");
    const meta = document.getElementById("cellMapMeta");
    const table = document.getElementById("cellTable");
    if (!section || !img || !meta || !table) return;
    if (lastResult) {
        lastResult = { ...lastResult, ...data };
    }

    section.style.display = "block";
    img.src = `data:image/png;base64,${data.overlay_b64}`;
    img.onclick = () => openZoom(img.src);
    meta.textContent = `${data.rows}×${data.cols} · ${data.method_used} · ${data.defect_count}/${data.cell_count} defect · loss ${data.power_loss || "0.00%"}`;

    const rows = data.defect_cells.length ? data.defect_cells : data.cells.slice(0, 20);
    const header = `<div class="cell-row" style="position:sticky;top:0;background:rgba(15,23,42,.96);color:#38bdf8;font-weight:700;z-index:1"><span>Cell</span><span>Status · Type · Size · Loss</span><span>Confidence</span></div>`;
    table.innerHTML = header + rows.map(cell => {
        const isDef = cell.prediction === "Defect" || cell.is_defect || cell.severity !== "None";
        const pred = cell.prediction || "Defect";
        return `
            <div class="cell-row ${isDef ? "defect" : "ok"}">
                <span>R${cell.row} C${cell.col}</span>
                <span>${pred}${cell.crack_type ? " · " + cell.crack_type : ""}${cell.crack_size_label ? " · " + cell.crack_size_label : (cell.crack_size ? " · " + cell.crack_size : "")}${cell.power_loss ? " · loss " + cell.power_loss : ""}</span>
                <span>${cell.confidence || ""}</span>
            </div>`;
    }).join("");

    if (!data.defect_cells.length) {
        table.insertAdjacentHTML("afterbegin", `<div class="cell-row ok"><span>All</span><span>No defective cells detected</span><span></span></div>`);
    }

    renderStructuredMaps(data);
}

function renderStructuredMaps(data) {
    const section = document.getElementById("structuredMapsSection");
    const typeImg = document.getElementById("defectTypeMapImg");
    const sizeImg = document.getElementById("crackSizeMapImg");
    if (!section || !typeImg || !sizeImg) return;

    if (data.defect_type_map_b64 && data.crack_size_map_b64) {
        section.style.display = "block";
        typeImg.src = `data:image/png;base64,${data.defect_type_map_b64}`;
        sizeImg.src = `data:image/png;base64,${data.crack_size_map_b64}`;
        typeImg.onclick = () => openZoom(typeImg.src);
        sizeImg.onclick = () => openZoom(sizeImg.src);
    } else {
        section.style.display = "none";
    }
}


// ══════════════════════════════════════════════════════
//  SAVE RESULT
// ══════════════════════════════════════════════════════

async function saveResult() {
    if (!lastResult) {
        showToast("Please analyze an image first.", "warning");
        return;
    }
    const btn = document.getElementById("saveBtn");
    btn.disabled = true; btn.textContent = "Saving ...";

    try {
        const payload = {
            ...lastResult,
            image_name: lastImageName,
            original_b64: lastOriginalB64 || lastResult.original_b64,
            heatmap_b64: lastHeatmapB64 || lastResult.heatmap_b64,
        };
        const res  = await fetch("/api/save-result", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (data.success) {
            document.getElementById("saveMsg").textContent = `✅ Saved to ${data.path || "Results/"}`;
            showToast("Result image saved to Results/ folder.", "success");
        } else {
            showToast("Save failed: " + data.error, "error");
        }
    } catch (e) {
        showToast("Save error: " + e.message, "error");
    }
    btn.disabled = false; btn.textContent = "💾 Save to Results/";
}


// ══════════════════════════════════════════════════════
//  STEP 3 — PDF REPORT DOWNLOAD
// ══════════════════════════════════════════════════════

async function downloadPDF() {
    if (!lastResult) {
        showToast("Please analyze an image first.", "warning"); return;
    }
    const btn = document.getElementById("pdfBtn");
    if (btn) { btn.disabled = true; btn.textContent = "Generating PDF ..."; }
    showToast("Generating PDF report ...", "info", 3000);

    try {
        const payload = {
            ...lastResult,
            image_name   : lastImageName,
            original_b64 : lastOriginalB64,
            heatmap_b64  : lastHeatmapB64,
        };

        const res = await fetch("/api/pdf-report", {
            method : "POST",
            headers: { "Content-Type": "application/json" },
            body   : JSON.stringify(payload),
        });

        if (!res.ok) {
            const err = await res.json();
            showToast("PDF error: " + (err.error || "Unknown"), "error"); return;
        }

        // Trigger download
        const blob = await res.blob();
        const url  = URL.createObjectURL(blob);
        const a    = document.createElement("a");
        a.href     = url;
        a.download = `EL_Report_${lastImageName.replace(/\.[^.]+$/,"")}.pdf`;
        a.click();
        URL.revokeObjectURL(url);
        showToast("PDF report downloaded!", "success");

    } catch (e) {
        showToast("PDF error: " + e.message, "error");
    } finally {
        if (btn) { btn.disabled = false; btn.textContent = "📄 Download PDF"; }
    }
}

function csvEscape(value) {
    const text = String(value ?? "");
    return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function downloadLocalCSV() {
    if (!lastResult) {
        showToast("Please analyze an image first.", "warning");
        return;
    }
    const rows = [
        ["Field", "Value"],
        ["Image", lastImageName || lastResult.image_name || ""],
        ["Pipeline", lastResult.pipeline || "Local (Residential) Structured"],
        ["Prediction", lastResult.prediction || ""],
        ["Confidence", lastResult.confidence || ""],
        ["Severity", lastResult.severity || ""],
        ["Action", lastResult.action || ""],
        ["Defective Cells", lastResult.defective_cell_count ?? ""],
        ["Primary Crack Type", lastResult.defect_type || ""],
        ["Crack Size", lastResult.crack_size || ""],
        ["Power Loss", lastResult.power_loss || ""],
    ];
    if (Array.isArray(lastResult.cells) && lastResult.cells.length) {
        rows.push([]);
        rows.push(["Cell", "Prediction", "Confidence", "Crack Type", "Micro/Macro Size", "Class", "Range", "Power Loss"]);
        lastResult.cells.forEach(c => rows.push([
            `R${c.row}C${c.col}`,
            c.prediction || (c.is_defect ? "Defect" : "Non-Defect"),
            c.confidence || "",
            c.crack_type_label || c.crack_type || "",
            c.crack_size_label || "",
            c.crack_size || "",
            c.crack_size_range || "",
            c.power_loss || c.power_loss_raw || "",
        ]));
    }
    const csv = rows.map(r => r.map(csvEscape).join(",")).join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${(lastImageName || "local_analysis").replace(/\.[^.]+$/, "")}_local_analysis.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
    showToast("CSV exported.", "success", 2500);
}


// ── Helper ───────────────────────────────────────────
function setEl(id, value) {
    const el = document.getElementById(id);
    if (el) el.textContent = value;
}
