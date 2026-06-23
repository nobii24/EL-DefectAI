import os
import random
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# ── Project modules ───────────────────────────────────────
from analysis    import analyze_prediction
from model_utils import load_checkpoint
from main        import save_result_image
from utils       import (load_history, clear_history,
                          get_history_stats, save_to_history)
from ui_styles   import (
    apply_styles,
    SEVERITY_COLORS, SEVERITY_EMOJI, ACTION_ICON, SEV_TAG,
    topbar_html, panel_header_html, pred_block_html,
    metric_grid_html, progress_bar_html, reco_strip_html,
    score_bar_html, quality_warn_html, heatmap_section_html,
    legend_html, stat_card_html, empty_placeholder_html,
    history_table_html, sidebar_brand_html,
)

# ══════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════
MODEL_PATH  = "model.pth"
DATASET_DIR = "dataset"
RESULTS_DIR = "Results"
IMG_SIZE    = 224
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(
    page_title="SolarAI — Defect Detection",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply all styles from ui_styles.py
apply_styles()


# ══════════════════════════════════════════════════════════
#  LOAD MODEL
# ══════════════════════════════════════════════════════════
@st.cache_resource
def get_model():
    model, class_names, backbone = load_checkpoint(MODEL_PATH, DEVICE)
    return model, class_names, backbone


# ══════════════════════════════════════════════════════════
#  GRAD-CAM (GPU-safe)
# ══════════════════════════════════════════════════════════
class GradCAM:
    def __init__(self, model):
        self.model       = model
        self.gradients   = None
        self.activations = None
        target = model.layer4[-1]
        target.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach()))
        target.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach()))

    def generate(self, tensor):
        self.model.zero_grad()
        output   = self.model(tensor)
        probs    = F.softmax(output, dim=1)[0].cpu()
        pred_idx = output.argmax(dim=1).item()
        output[0, pred_idx].backward()
        weights  = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam      = (weights * self.activations).sum(dim=1).squeeze()
        cam      = F.relu(torch.tensor(cam.cpu().numpy())).numpy()
        cam      = cam - cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam, pred_idx, probs.detach().numpy()


preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def apply_heatmap(pil_image, cam):
    w, h     = pil_image.size
    orig     = np.array(pil_image)
    cam_r    = cv2.resize(cam, (w, h))
    heat     = cv2.applyColorMap((cam_r * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return Image.fromarray((0.55 * orig + 0.45 * heat_rgb).astype(np.uint8))


def run_pipeline_ui(pil_image, image_name, model, class_names):
    tensor               = preprocess(pil_image).unsqueeze(0).to(DEVICE)
    gc                   = GradCAM(model)
    cam, pred_idx, probs = gc.generate(tensor)
    overlay              = apply_heatmap(pil_image, cam)
    result               = analyze_prediction(probs, class_names)
    save_to_history(image_name, result)
    return overlay, result


# ══════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown(sidebar_brand_html(), unsafe_allow_html=True)

        page = st.radio(
            "Navigation",
            ["🔍  Analyze", "📊  Dashboard", "📁  Saved Results"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("**MODEL**")
        try:
            ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
            st.markdown(f"- Backbone `{ck.get('backbone','resnet50')}`")
            st.markdown(f"- Classes `{' · '.join(ck['class_names'])}`")
            st.markdown(f"- Input `{ck.get('img_size',224)} × {ck.get('img_size',224)} px`")
            if ck.get("best_acc"):
                st.markdown(f"- Best acc `{ck['best_acc']*100:.2f}%`")
            st.markdown(f"- Device `{'GPU ⚡' if DEVICE.type=='cuda' else 'CPU'}`")
        except Exception:
            st.warning("model.pth not found")

        st.markdown("---")
        stats = get_history_stats()
        st.markdown("**SESSION STATS**")
        st.markdown(f"- Analyzed `{stats['total']}` images")
        if stats["total"] > 0:
            st.markdown(f"- Defect rate `{stats['defect_pct']}%`")
            st.markdown(f"- Avg confidence `{stats['avg_confidence']}%`")
        st.markdown("---")
        st.caption("Phase 6 — Final Integration")
        st.caption("Use **›** to collapse sidebar")
    return page


# ══════════════════════════════════════════════════════════
#  PAGE: ANALYZE
# ══════════════════════════════════════════════════════════
def page_analyze(model, class_names):
    device_badge = f"ResNet50 · {'GPU ⚡' if DEVICE.type=='cuda' else 'CPU'} · 224px"
    st.markdown(
        topbar_html(
            "Solar Cell Defect Detection",
            "AI-powered crack & defect analysis · Grad-CAM · Auto history logging",
            device_badge,
        ),
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.05, 0.95], gap="medium")

    pil_image  = None
    image_name = "image.png"

    # ── LEFT: Image input ─────────────────────────────────
    with left:
        st.markdown(panel_header_html("Input Image"), unsafe_allow_html=True)

        source = st.radio(
            "Image Source",
            ["📤  Upload Image", "🎲  Random from Dataset"],
            horizontal=True, label_visibility="collapsed",
        )

        if source == "📤  Upload Image":
            uploaded = st.file_uploader(
                "Drop PNG / JPG here", type=["png","jpg","jpeg"],
                label_visibility="collapsed",
            )
            if uploaded:
                pil_image  = Image.open(uploaded).convert("RGB")
                image_name = uploaded.name
                st.session_state.pop("rand_img",  None)
                st.session_state.pop("rand_name", None)
        else:
            c1, c2 = st.columns(2, gap="small")
            with c1:
                if st.button("🎲  Pick Random"):
                    imgs = list((Path(DATASET_DIR)/"test").rglob("*.png")) + \
                           list((Path(DATASET_DIR)/"test").rglob("*.jpg"))
                    if imgs:
                        chosen = random.choice(imgs)
                        st.session_state["rand_img"]  = Image.open(chosen).convert("RGB")
                        st.session_state["rand_name"] = chosen.name
            with c2:
                if st.button("✖  Reset"):
                    for k in ["rand_img","rand_name","pipeline_out",
                              "last_image","last_name"]:
                        st.session_state.pop(k, None)
                    st.rerun()

            if "rand_img" in st.session_state:
                pil_image  = st.session_state["rand_img"]
                image_name = st.session_state.get("rand_name","image.png")
                st.caption(f"📄 {image_name}")

        if pil_image:
            st.image(pil_image, use_container_width=True)
        else:
            st.markdown(
                empty_placeholder_html("drop image or pick random →"),
                unsafe_allow_html=True,
            )

    # ── RIGHT: Results ────────────────────────────────────
    with right:
        st.markdown(panel_header_html("Analysis Results"), unsafe_allow_html=True)

        if pil_image is None:
            st.markdown(
                empty_placeholder_html("← select image · then analyze"),
                unsafe_allow_html=True,
            )
        else:
            if st.button("⚡  Analyze Image"):
                with st.spinner("Running quality check → inference → Grad-CAM ..."):
                    overlay, result = run_pipeline_ui(
                        pil_image, image_name, model, class_names
                    )
                    st.session_state.update({
                        "pipeline_out": {"overlay": overlay, "result": result},
                        "last_image"  : pil_image,
                        "last_name"   : image_name,
                    })
                    st.rerun()

            out = st.session_state.get("pipeline_out")

            if out:
                res       = out["result"]
                is_def    = res["is_defect"]
                lbl_color = "#ff5566" if is_def else "#33dd88"
                icon_cls  = "pred-icon-d" if is_def else "pred-icon-nd"
                icon_char = "⚠" if is_def else "✓"
                sev       = res["severity"]
                sev_color = SEVERITY_COLORS.get(sev, "#9090b8")
                sev_emoji = SEVERITY_EMOJI.get(sev, "")
                act_icon  = ACTION_ICON.get(res["action"], "⚪")
                conf_pct  = res["confidence"] * 100

                st.markdown(
                    pred_block_html(res["label"], lbl_color, icon_cls, icon_char),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    metric_grid_html(res["confidence_pct"], lbl_color,
                                     sev_emoji, sev, sev_color),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    progress_bar_html(conf_pct, lbl_color),
                    unsafe_allow_html=True,
                )
                st.markdown(
                    reco_strip_html(act_icon, res["action"], res["recommendation"]),
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="score-header">Class Scores</div>',
                            unsafe_allow_html=True)
                for cls, score in res["all_scores"].items():
                    color = "#ff5566" if cls == "Defect" else "#33dd88"
                    st.markdown(score_bar_html(cls, score, color),
                                unsafe_allow_html=True)

    # ── GRAD-CAM ──────────────────────────────────────────
    if st.session_state.get("pipeline_out"):
        out = st.session_state["pipeline_out"]
        st.markdown(heatmap_section_html(), unsafe_allow_html=True)

        h1, h2, h3 = st.columns([1, 1, 0.6], gap="medium")
        with h1:
            st.image(st.session_state["last_image"],
                     caption="Original Image", use_container_width=True)
        with h2:
            st.image(out["overlay"],
                     caption="Grad-CAM Overlay", use_container_width=True)
        with h3:
            st.markdown(legend_html(), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        _, sc, _ = st.columns([0.33, 0.34, 0.33])
        with sc:
            if st.button("💾  Save to Results/"):
                path = save_result_image(
                    st.session_state["last_image"],
                    out["overlay"],
                    out["result"],
                    st.session_state.get("last_name","result.png"),
                )
                st.success(f"✅ Saved → {path}")


# ══════════════════════════════════════════════════════════
#  PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════
def page_dashboard():
    st.markdown(
        topbar_html("Analysis Dashboard",
                    "History statistics & trends from history.csv", ""),
        unsafe_allow_html=True,
    )

    stats = get_history_stats()
    rows  = load_history()

    if stats["total"] == 0:
        st.markdown(
            empty_placeholder_html("No history yet — analyze some images first."),
            unsafe_allow_html=True,
        )
        return

    # Stat cards
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    cards = [
        (str(stats["total"]),           "#e8e8ff", "Total Analyzed"),
        (str(stats["defect_count"]),    "#ff5566", "Defects Found"),
        (f"{stats['defect_pct']}%",     "#ff8800", "Defect Rate"),
        (f"{stats['avg_confidence']}%", "#7c7cff", "Avg Confidence"),
    ]
    for col, (val, color, lbl) in zip([c1,c2,c3,c4], cards):
        with col:
            st.markdown(stat_card_html(val, color, lbl), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts
    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        st.caption("SEVERITY BREAKDOWN")
        if stats["severity_counts"]:
            import pandas as pd
            st.bar_chart(
                pd.DataFrame(list(stats["severity_counts"].items()),
                             columns=["Severity","Count"]).set_index("Severity"),
                color="#7c7cff",
            )
    with ch2:
        st.caption("ACTION BREAKDOWN")
        if stats["action_counts"]:
            import pandas as pd
            st.bar_chart(
                pd.DataFrame(list(stats["action_counts"].items()),
                             columns=["Action","Count"]).set_index("Action"),
                color="#ff6b8a",
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption(f"FULL HISTORY — {len(rows)} RECORDS (NEWEST FIRST)")
    st.markdown(history_table_html(rows, SEV_TAG), unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    ex1, _, ex3 = st.columns(3, gap="medium")
    with ex1:
        import pandas as pd, io
        if rows:
            buf = io.StringIO()
            pd.DataFrame(rows).to_csv(buf, index=False)
            st.download_button("📥  Export CSV", data=buf.getvalue(),
                               file_name="solar_analysis_history.csv",
                               mime="text/csv")
    with ex3:
        if st.button("🗑  Clear History"):
            clear_history()
            st.success("History cleared.")
            st.rerun()


# ══════════════════════════════════════════════════════════
#  PAGE: SAVED RESULTS
# ══════════════════════════════════════════════════════════
def page_saved():
    st.markdown(
        topbar_html("Saved Results",
                    "Grad-CAM result images saved to Results/", ""),
        unsafe_allow_html=True,
    )
    rp   = Path(RESULTS_DIR)
    imgs = sorted(rp.glob("*.png"), key=os.path.getmtime, reverse=True) \
           if rp.exists() else []

    if not imgs:
        st.markdown(
            empty_placeholder_html("No saved results yet.<br>Analyze an image and click Save."),
            unsafe_allow_html=True,
        )
        return

    st.caption(f"{len(imgs)} SAVED RESULTS")
    cols = st.columns(3, gap="medium")
    for i, p in enumerate(imgs):
        with cols[i % 3]:
            st.image(str(p), caption=p.stem, use_container_width=True)


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════
def main():
    page = render_sidebar()
    try:
        model, class_names, backbone = get_model()
    except Exception as e:
        st.error(f"❌ Could not load model.pth — {e}")
        return

    if "Analyze" in page:
        page_analyze(model, class_names)
    elif "Dashboard" in page:
        page_dashboard()
    else:
        page_saved()


if __name__ == "__main__":
    main()
