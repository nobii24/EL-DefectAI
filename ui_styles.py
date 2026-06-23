"""
ui_styles.py — All CSS styles for SolarAI Dashboard
=====================================================
Import this in app.py with:
    from ui_styles import apply_styles, SEVERITY_COLORS, SEVERITY_EMOJI, ACTION_ICON, SEV_TAG

To update the UI appearance, only edit THIS file — never touch app.py logic.
"""

import streamlit as st


# ══════════════════════════════════════════════════════════
#  CONSTANTS — used across app.py
# ══════════════════════════════════════════════════════════
SEVERITY_COLORS = {
    "High"     : "#ff4444",
    "Medium"   : "#ff8800",
    "Low"      : "#ffcc00",
    "None"     : "#00cc66",
    "Uncertain": "#8888ff",
}

SEVERITY_EMOJI = {
    "High"     : "🔴",
    "Medium"   : "🟠",
    "Low"      : "🟡",
    "None"     : "✅",
    "Uncertain": "🔍",
}

ACTION_ICON = {
    "REPLACE": "🔴",
    "INSPECT": "🟠",
    "MONITOR": "🟡",
    "CLEAR"  : "🟢",
    "RECHECK": "🔵",
}

SEV_TAG = {
    "High"     : "tag-high",
    "Medium"   : "tag-medium",
    "Low"      : "tag-low",
    "None"     : "tag-none",
    "Uncertain": "tag-uncertain",
}


# ══════════════════════════════════════════════════════════
#  MAIN STYLE FUNCTION — call once at top of app.py
# ══════════════════════════════════════════════════════════
def apply_styles():
    """Injects all CSS into the Streamlit page."""
    st.markdown(_CSS, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  HTML COMPONENT BUILDERS
#  These return HTML strings — use with st.markdown(..., unsafe_allow_html=True)
# ══════════════════════════════════════════════════════════

def topbar_html(title: str, subtitle: str, badge: str) -> str:
    return f"""
    <div class="topbar">
        <div>
            <div class="topbar-title">⚡ <span>{title}</span></div>
            <div class="topbar-sub">{subtitle}</div>
        </div>
        <div class="topbar-badge">{badge}</div>
    </div>
    """


def panel_header_html(label: str) -> str:
    return f"""
    <div class="panel-header">
        <span class="panel-dot"></span>
        <span class="panel-label">{label}</span>
    </div>
    """


def pred_block_html(label: str, lbl_color: str,
                    icon_cls: str, icon_char: str) -> str:
    return f"""
    <div class="pred-block">
        <div class="pred-icon {icon_cls}">{icon_char}</div>
        <div>
            <div class="pred-lbl" style="color:{lbl_color}">{label}</div>
            <div class="pred-sub">primary prediction · auto-saved to history</div>
        </div>
    </div>
    """


def metric_grid_html(conf_pct: str, conf_color: str,
                     sev_emoji: str, sev: str, sev_color: str) -> str:
    return f"""
    <div class="metric-grid">
        <div class="metric-tile">
            <div class="metric-tile-label">Confidence</div>
            <div class="metric-tile-value" style="color:{conf_color}">
                {conf_pct}
            </div>
        </div>
        <div class="metric-tile">
            <div class="metric-tile-label">Severity</div>
            <div class="metric-tile-value" style="color:{sev_color}">
                {sev_emoji} {sev}
            </div>
        </div>
    </div>
    """


def progress_bar_html(pct: float, color: str) -> str:
    return f"""
    <div class="prog-wrap">
        <div class="prog-track">
            <div class="prog-fill" style="width:{pct:.1f}%;background:{color};"></div>
        </div>
    </div>
    """


def reco_strip_html(act_icon: str, action: str, recommendation: str) -> str:
    return f"""
    <div class="reco-strip">
        {act_icon} <b style="color:#9090b8;">{action}</b> — {recommendation}
    </div>
    """


def score_bar_html(cls: str, score: str, color: str) -> str:
    pct = float(score.replace("%", ""))
    return f"""
    <div class="score-row">
        <span class="score-cls">{cls}</span>
        <div class="score-bar-bg">
            <div class="score-bar-fill" style="width:{pct}%;background:{color};"></div>
        </div>
        <span class="score-val">{score}</span>
    </div>
    """


def quality_warn_html(warning: str) -> str:
    return f'<div class="quality-warn">{warning}</div>'


def heatmap_section_html() -> str:
    return """
    <div class="heatmap-section">
        <div class="heatmap-header">
            <span class="heatmap-label">Grad-CAM · Region of Interest</span>
            <span class="heatmap-tag">layer4 · ResNet50</span>
        </div>
    </div>
    """


def legend_html() -> str:
    return """
    <div class="legend">
        <div class="legend-title">How to Read</div>
        <div class="legend-row">
            <div class="legend-dot" style="background:#ff4444;"></div>
            <div>
                <div class="legend-lbl">Red / Yellow</div>
                <div class="legend-desc">Highest attention — likely defect region</div>
            </div>
        </div>
        <div class="legend-row">
            <div class="legend-dot" style="background:#4488ff;"></div>
            <div>
                <div class="legend-lbl">Blue / Purple</div>
                <div class="legend-desc">Low attention — background areas</div>
            </div>
        </div>
        <div class="legend-note">
            Grad-CAM backpropagates through layer4 of ResNet50
            to compute gradient-weighted activation maps.
        </div>
    </div>
    """


def stat_card_html(value: str, color: str, label: str) -> str:
    return f"""
    <div class="stat-card">
        <div class="stat-card-val" style="color:{color}">{value}</div>
        <div class="stat-card-lbl">{label}</div>
    </div>
    """


def empty_placeholder_html(message: str) -> str:
    return f"""
    <div style="height:260px;display:flex;align-items:center;
                justify-content:center;border:1px dashed #1e1e3a;
                border-radius:10px;margin-top:0.5rem;">
        <span style="font-family:'IBM Plex Mono',monospace;
                     font-size:0.7rem;color:#22223a;">
            {message}
        </span>
    </div>
    """


def history_table_html(rows: list, sev_tag_map: dict, limit: int = 50) -> str:
    html = """
    <div style="background:#0d0d1c;border:1px solid #16162e;
                border-radius:12px;overflow:hidden;">
    <table class="hist-table"><thead><tr>
        <th>Timestamp</th><th>Image</th><th>Prediction</th>
        <th>Conf%</th><th>Severity</th><th>Action</th>
    </tr></thead><tbody>
    """
    for r in rows[:limit]:
        pred_tag = "tag-defect" if r["prediction"] == "Defect" else "tag-nodefect"
        sev_tag  = sev_tag_map.get(r["severity"], "")
        html += f"""
        <tr>
            <td>{r['timestamp']}</td>
            <td>{r['image_name']}</td>
            <td class="{pred_tag}">{r['prediction']}</td>
            <td>{r['confidence']}%</td>
            <td class="{sev_tag}">{r['severity']}</td>
            <td>{r['action']}</td>
        </tr>"""
    html += "</tbody></table></div>"
    return html


def sidebar_brand_html() -> str:
    return """
    <div class="sidebar-brand">
        <div class="logo">⚡ SolarAI</div>
        <div class="tagline">defect detection system v1.0</div>
    </div>
    """


# ══════════════════════════════════════════════════════════
#  CSS — edit here to change any visual appearance
# ══════════════════════════════════════════════════════════
_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Outfit:wght@300;400;600;700;900&display=swap');

/* ── Reset & Base ─────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"], .stApp {
    font-family: 'Outfit', sans-serif;
    background: #070710 !important;
    color: #c8c8e0;
}
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #0e0e1a; }
::-webkit-scrollbar-thumb { background: #2a2a4a; border-radius: 4px; }

/* ── Sidebar ──────────────────────────────────────────── */
section[data-testid="stSidebar"] > div {
    background: #0b0b16 !important;
    border-right: 1px solid #16162a;
    padding-top: 0 !important;
}
section[data-testid="stSidebar"] * { color: #9090b8 !important; }
section[data-testid="stSidebar"] code {
    background: #16162a !important; color: #7c7cff !important;
    border-radius: 4px; padding: 1px 6px;
}
.sidebar-brand {
    padding: 1.4rem 1.2rem 1rem;
    border-bottom: 1px solid #16162a;
    margin-bottom: 0.8rem;
}
.sidebar-brand .logo    { font-size: 1.05rem; font-weight: 700; color: #e0e0ff !important; }
.sidebar-brand .tagline {
    font-size: 0.62rem; color: #33334a !important;
    font-family: 'IBM Plex Mono', monospace; margin-top: 2px;
}

/* ── Main layout ──────────────────────────────────────── */
.main .block-container {
    padding: 0 2rem 2rem 2rem !important;
    max-width: 100% !important;
}

/* ── Topbar ───────────────────────────────────────────── */
.topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 1rem 0 0.8rem; border-bottom: 1px solid #12122a;
    margin-bottom: 1.4rem;
}
.topbar-title {
    font-size: 1.2rem; font-weight: 700; color: #e8e8ff;
    letter-spacing: -0.01em;
}
.topbar-title span {
    background: linear-gradient(90deg, #7c7cff, #ff6b8a);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.topbar-sub   { font-size: 0.68rem; color: #33334a; font-family: 'IBM Plex Mono', monospace; margin-top: 2px; }
.topbar-badge {
    background: #12122a; border: 1px solid #1e1e3a; border-radius: 6px;
    padding: 0.3rem 0.7rem; font-size: 0.65rem;
    font-family: 'IBM Plex Mono', monospace; color: #5a5a8a;
}

/* ── Panel ────────────────────────────────────────────── */
.panel-header {
    padding: 0.6rem 1rem; border-bottom: 1px solid #16162e;
    background: #0a0a18; display: flex; align-items: center; gap: 0.5rem;
    border-radius: 14px 14px 0 0; border: 1px solid #16162e;
}
.panel-label { font-size: 0.58rem; font-family: 'IBM Plex Mono', monospace; letter-spacing: 0.18em; text-transform: uppercase; color: #33334a; }
.panel-dot   { width: 6px; height: 6px; border-radius: 50%; background: #2a2a4a; display: inline-block; }

/* ── Prediction block ─────────────────────────────────── */
.pred-block {
    display: flex; align-items: center; gap: 0.8rem;
    padding: 0.9rem 1rem; background: #0a0a18;
    border-radius: 10px; margin-bottom: 0.8rem; border: 1px solid #16162e;
}
.pred-icon {
    width: 38px; height: 38px; border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem; flex-shrink: 0;
}
.pred-icon-d  { background: #2a0808; border: 1px solid #5a1a1a; }
.pred-icon-nd { background: #082a14; border: 1px solid #1a5a2a; }
.pred-lbl { font-size: 1.35rem; font-weight: 700; line-height: 1; letter-spacing: -0.02em; }
.pred-sub { font-size: 0.62rem; font-family: 'IBM Plex Mono', monospace; color: #33334a; margin-top: 3px; }

/* ── Metric grid ──────────────────────────────────────── */
.metric-grid  { display: grid; grid-template-columns: 1fr 1fr; gap: 0.55rem; margin-bottom: 0.8rem; }
.metric-tile  { background: #0a0a18; border: 1px solid #16162e; border-radius: 10px; padding: 0.65rem 0.85rem; }
.metric-tile-label { font-size: 0.56rem; font-family: 'IBM Plex Mono', monospace; letter-spacing: 0.15em; text-transform: uppercase; color: #33334a; margin-bottom: 0.25rem; }
.metric-tile-value { font-size: 1.25rem; font-weight: 700; line-height: 1; letter-spacing: -0.02em; }

/* ── Progress bar ─────────────────────────────────────── */
.prog-wrap  { margin: 0.4rem 0 0.8rem; }
.prog-track { background: #16162e; border-radius: 999px; height: 5px; overflow: hidden; }
.prog-fill  { height: 100%; border-radius: 999px; transition: width 0.5s ease; }

/* ── Recommendation strip ─────────────────────────────── */
.reco-strip {
    border-left: 3px solid #7c7cff; background: #0a0a18;
    border-radius: 0 8px 8px 0; padding: 0.6rem 0.85rem;
    font-size: 0.75rem; color: #7070a0;
    font-family: 'IBM Plex Mono', monospace; margin-bottom: 0.8rem; line-height: 1.5;
}

/* ── Score bars ───────────────────────────────────────── */
.score-header  { font-size: 0.56rem; font-family: 'IBM Plex Mono', monospace; letter-spacing: 0.15em; color: #33334a; text-transform: uppercase; margin-bottom: 0.5rem; }
.score-row     { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.5rem; }
.score-cls     { font-size: 0.7rem; font-weight: 600; width: 85px; flex-shrink: 0; color: #9090b8; }
.score-bar-bg  { flex: 1; background: #16162e; border-radius: 999px; height: 5px; overflow: hidden; }
.score-bar-fill { height: 100%; border-radius: 999px; }
.score-val     { font-size: 0.68rem; font-family: 'IBM Plex Mono', monospace; color: #55557a; width: 44px; text-align: right; flex-shrink: 0; }

/* ── Quality warning ──────────────────────────────────── */
.quality-warn {
    background: #1a1200; border: 1px solid #3a2800;
    border-left: 3px solid #ffaa00; border-radius: 0 8px 8px 0;
    padding: 0.6rem 0.85rem; font-size: 0.75rem; color: #aa8800;
    font-family: 'IBM Plex Mono', monospace; margin-bottom: 0.7rem; line-height: 1.5;
}

/* ── Heatmap section ──────────────────────────────────── */
.heatmap-section {
    margin-top: 1.2rem; background: #0d0d1c;
    border: 1px solid #16162e; border-radius: 14px; overflow: hidden;
}
.heatmap-header {
    padding: 0.6rem 1rem; border-bottom: 1px solid #16162e;
    background: #0a0a18; display: flex; align-items: center; justify-content: space-between;
}
.heatmap-label { font-size: 0.58rem; font-family: 'IBM Plex Mono', monospace; letter-spacing: 0.18em; text-transform: uppercase; color: #33334a; }
.heatmap-tag   { font-size: 0.58rem; font-family: 'IBM Plex Mono', monospace; color: #22223a; }

/* ── Legend ───────────────────────────────────────────── */
.legend        { background: #0a0a18; border: 1px solid #16162e; border-radius: 10px; padding: 0.85rem; }
.legend-title  { font-size: 0.56rem; font-family: 'IBM Plex Mono', monospace; letter-spacing: 0.15em; text-transform: uppercase; color: #33334a; margin-bottom: 0.7rem; }
.legend-row    { display: flex; align-items: flex-start; gap: 0.55rem; margin-bottom: 0.6rem; }
.legend-dot    { width: 7px; height: 7px; border-radius: 50%; margin-top: 4px; flex-shrink: 0; }
.legend-lbl    { font-size: 0.72rem; color: #9090b8; font-weight: 600; }
.legend-desc   { font-size: 0.66rem; color: #44446a; margin-top: 1px; line-height: 1.4; }
.legend-note   { font-size: 0.64rem; color: #33334a; font-family: 'IBM Plex Mono', monospace; margin-top: 0.65rem; border-top: 1px solid #16162e; padding-top: 0.65rem; line-height: 1.6; }

/* ── Stats cards ──────────────────────────────────────── */
.stat-card     { background: #0d0d1c; border: 1px solid #16162e; border-radius: 12px; padding: 1rem 1.1rem; text-align: center; }
.stat-card-val { font-size: 1.8rem; font-weight: 700; line-height: 1; letter-spacing: -0.03em; }
.stat-card-lbl { font-size: 0.6rem; font-family: 'IBM Plex Mono', monospace; letter-spacing: 0.15em; text-transform: uppercase; color: #33334a; margin-top: 0.3rem; }

/* ── History table ────────────────────────────────────── */
.hist-table    { width: 100%; border-collapse: collapse; }
.hist-table th {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.58rem;
    letter-spacing: 0.15em; text-transform: uppercase;
    color: #33334a; padding: 0.5rem 0.8rem;
    border-bottom: 1px solid #16162e; text-align: left;
}
.hist-table td { padding: 0.5rem 0.8rem; border-bottom: 1px solid #0f0f1c; color: #9090b8; font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; }
.hist-table tr:hover td { background: #0f0f1c; }
.tag-defect    { color: #ff5566; font-weight: 600; }
.tag-nodefect  { color: #33dd88; font-weight: 600; }
.tag-high      { color: #ff4444; }
.tag-medium    { color: #ff8800; }
.tag-low       { color: #ffcc00; }
.tag-none      { color: #00cc66; }
.tag-uncertain { color: #8888ff; }

/* ── Buttons ──────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #4a4aff 0%, #ff4a7a 100%) !important;
    color: #fff !important; border: none !important; border-radius: 9px !important;
    font-family: 'Outfit', sans-serif !important; font-weight: 600 !important;
    font-size: 0.84rem !important; padding: 0.48rem 1.1rem !important;
    width: 100% !important; letter-spacing: 0.01em !important;
    box-shadow: 0 4px 18px rgba(74,74,255,0.22) !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    opacity: 0.87 !important;
    transform: translateY(-1px) !important;
}

/* ── File uploader ────────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: #0a0a18 !important;
    border: 1px dashed #2a2a4a !important;
    border-radius: 10px !important;
}

/* ── Image captions ───────────────────────────────────── */
[data-testid="stImage"] p {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.6rem !important; color: #33334a !important;
    text-align: center !important;
}

/* ── Hide Streamlit chrome ────────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="collapsedControl"] { display: flex !important; }
</style>
"""
