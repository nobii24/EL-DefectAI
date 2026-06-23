import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_HISTORY = Path("history.csv")
DEFAULT_OUTPUT = Path("Model Images/power_loss_pipeline_comparison.png")
DEFAULT_INDUSTRIAL_OUTPUT = Path("Model Images/industrial_power_loss_diagram.png")
DEFAULT_RESIDENTIAL_OUTPUT = Path("Model Images/residential_power_loss_diagram.png")

SIZE_ORDER = ["None", "Small/Micro", "Medium", "Large/Macro"]
PIPELINE_COLORS = {
    "Industrial": "#2563eb",
    "Residential": "#f97316",
}


def parse_percent(value):
    match = re.search(r"-?\d+(?:\.\d+)?", str(value or ""))
    return float(match.group(0)) if match else None


def normalize_pipeline(value):
    text = str(value or "").strip().lower()
    if "industrial" in text:
        return "Industrial"
    if "local" in text or "residential" in text:
        return "Residential"
    return None


def normalize_size(value, prediction, loss):
    text = str(value or "").strip().lower()
    pred = str(prediction or "").strip().lower()
    if (pred == "non-defect" and float(loss or 0.0) <= 0.05) or text in {"", "none", "no crack"}:
        return "None"
    if "small" in text or "micro" in text:
        return "Small/Micro"
    if "medium" in text:
        return "Medium"
    if "large" in text or "macro" in text:
        return "Large/Macro"
    return "Large/Macro"


def load_power_loss_data(history_path):
    grouped = defaultdict(lambda: defaultdict(list))
    with open(history_path, newline="") as file:
        for row in csv.DictReader(file):
            pipeline = normalize_pipeline(row.get("pipeline"))
            loss = parse_percent(row.get("power_loss"))
            if pipeline is None or loss is None:
                continue
            size = normalize_size(row.get("crack_size"), row.get("prediction"), loss)
            grouped[pipeline][size].append(loss)
    return grouped


def ordered_values(grouped, pipeline):
    return [grouped[pipeline].get(size, []) for size in SIZE_ORDER]


def add_formula_header(fig, y_pos=0.965):
    fig.text(
        0.06,
        y_pos,
        r"$\mathrm{Output\ Power\ Loss\ (\%)} = \frac{P_{ref} - P_{sample}}{P_{ref}} \times 100$",
        fontsize=20,
        ha="left",
        va="center",
    )
    fig.text(
        0.94,
        y_pos,
        "(1)",
        fontsize=16,
        fontweight="bold",
        ha="right",
        va="center",
    )


def save_grouped_chart(grouped, output_path):
    fig, ax = plt.subplots(1, 1, figsize=(12, 8), dpi=300)
    add_formula_header(fig, y_pos=0.95)
    
    positions = np.arange(1, len(SIZE_ORDER) + 1)
    width = 0.35
    
    rng = np.random.default_rng(42)
    
    max_val = 0
    
    for i, pipeline in enumerate(["Industrial", "Residential"]):
        values = ordered_values(grouped, pipeline)
        color = PIPELINE_COLORS[pipeline]
        offset = -width/2 if i == 0 else width/2
        pos = positions + offset
        
        box = ax.boxplot(
            values,
            positions=pos,
            widths=width * 0.75,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111827", "linewidth": 1.5},
            boxprops={"edgecolor": "#334155", "linewidth": 1.2},
            whiskerprops={"color": "#64748b", "linewidth": 1.2},
            capprops={"color": "#64748b", "linewidth": 1.2},
        )
        for patch in box["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.3)
            
        means_x, means_y = [], []
        for p, vals in zip(pos, values):
            if not vals:
                continue
            max_val = max(max_val, max(vals))
            jitter = rng.normal(0, 0.03, size=len(vals))
            ax.scatter(
                np.full(len(vals), p) + jitter,
                vals,
                s=30,
                color=color,
                alpha=0.7,
                edgecolors="white",
                linewidths=0.5,
                zorder=3,
                label=pipeline if p == pos[0] else "" 
            )
            means_x.append(p)
            means_y.append(float(np.mean(vals)))
            ax.text(
                p,
                max(vals) + 1.5,
                f"n={len(vals)}",
                ha="center",
                va="bottom",
                fontsize=10,
                color="#475569",
            )
        
        if means_x:
            ax.plot(means_x, means_y, color=color, marker="o", linewidth=2, markersize=6, linestyle="-", alpha=0.8)

    ax.axhline(10, color="#dc2626", linestyle="--", linewidth=1.5, alpha=0.8)
    ax.text(4.45, 10, "10% threshold", color="#dc2626", fontsize=12, va="bottom", ha="right")
    
    ax.set_title("Power Loss Comparison: Industrial vs Residential Pipelines", fontsize=16, fontweight="bold", pad=20)
    ax.set_xticks(positions)
    ax.set_xticklabels(SIZE_ORDER, rotation=0, fontsize=14)
    ax.set_ylabel("Output Power Loss (%)", fontsize=14)
    ax.set_xlabel("Detected crack/defect size group", fontsize=14)
    
    ax.set_ylim(0, min(50, max_val + 10))
    ax.tick_params(axis='y', labelsize=12)
    
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.5)
    ax.set_axisbelow(True)
    
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_elements = [
        Patch(facecolor=PIPELINE_COLORS["Industrial"], edgecolor='#334155', alpha=0.5, label='Industrial (Faster R-CNN)'),
        Patch(facecolor=PIPELINE_COLORS["Residential"], edgecolor='#334155', alpha=0.5, label='Residential (ResNet50)'),
        Line2D([0], [0], color='#111827', marker='o', linewidth=2, markersize=6, label='Mean loss')
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=12, frameon=True)
    
    fig.text(
        0.06,
        0.03,
        "Power-loss distribution from saved app history. Points are individual analyses; boxes show spread; lines connect group means.",
        fontsize=12,
        color="#334155",
        ha="left",
    )
    
    fig.tight_layout(rect=[0.04, 0.06, 0.98, 0.92])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_single(grouped, pipeline, output_path, title):
    fig, ax = plt.subplots(1, 1, figsize=(8, 6.5), dpi=300)
    add_formula_header(fig, y_pos=0.96)
    
    values = ordered_values(grouped, pipeline)
    color = PIPELINE_COLORS[pipeline]
    positions = np.arange(1, len(SIZE_ORDER) + 1)

    box = ax.boxplot(
        values,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111827", "linewidth": 1.5},
        boxprops={"edgecolor": "#334155", "linewidth": 1.2},
        whiskerprops={"color": "#64748b", "linewidth": 1.2},
        capprops={"color": "#64748b", "linewidth": 1.2},
    )
    for patch in box["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.3)

    rng = np.random.default_rng(42)
    means_x, means_y = [], []
    for pos, vals in zip(positions, values):
        if not vals:
            continue
        jitter = rng.normal(0, 0.045, size=len(vals))
        ax.scatter(
            np.full(len(vals), pos) + jitter,
            vals,
            s=30,
            color=color,
            alpha=0.7,
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )
        means_x.append(pos)
        means_y.append(float(np.mean(vals)))
        ax.text(
            pos,
            max(vals) + 1.0,
            f"n={len(vals)}",
            ha="center",
            va="bottom",
            fontsize=10,
            color="#475569",
        )

    if means_x:
        ax.plot(means_x, means_y, color="#111827", marker="o", linewidth=2, markersize=6, label="Mean loss")

    ax.axhline(10, color="#dc2626", linestyle="--", linewidth=1.5, alpha=0.88)
    ax.text(4.45, 10, "10% threshold", color="#dc2626", fontsize=12, va="bottom", ha="right")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=15)
    ax.set_xticks(positions)
    ax.set_xticklabels(SIZE_ORDER, rotation=15, ha="right", fontsize=14)
    ax.set_ylabel("Output Power Loss (%)", fontsize=14)
    ax.set_xlabel("Detected crack/defect size group", fontsize=14)
    ax.tick_params(axis='y', labelsize=12)
    
    max_val = max([max(v) for v in values if v] or [0])
    ax.set_ylim(0, min(50, max_val + 8))
    
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.5)
    ax.set_axisbelow(True)

    ax.legend(loc="upper left", fontsize=12, frameon=True)
    fig.tight_layout(rect=[0.035, 0.06, 0.985, 0.90])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate power-loss percentage diagrams for both pipelines.")
    parser.add_argument("--history", default=str(DEFAULT_HISTORY))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--separate", action="store_true", help="Also save separate industrial and residential figures.")
    args = parser.parse_args()

    grouped = load_power_loss_data(Path(args.history))
    save_grouped_chart(grouped, Path(args.output))
    print(f"[SAVED] {args.output}")

    if args.separate:
        save_single(
            grouped,
            "Industrial",
            DEFAULT_INDUSTRIAL_OUTPUT,
            "Industrial pipeline - Faster R-CNN / raw EL outputs",
        )
        save_single(
            grouped,
            "Residential",
            DEFAULT_RESIDENTIAL_OUTPUT,
            "Residential pipeline - ResNet50 structured outputs",
        )
        print(f"[SAVED] {DEFAULT_INDUSTRIAL_OUTPUT}")
        print(f"[SAVED] {DEFAULT_RESIDENTIAL_OUTPUT}")


if __name__ == "__main__":
    main()
