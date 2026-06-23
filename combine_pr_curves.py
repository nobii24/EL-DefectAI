from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


LOCAL_PR = Path("Model Images/local_resnet50_pr_curve.png")
INDUSTRIAL_PR = Path("Model Images/industrial_faster_rcnn_pr_curve_subset60.png")
OUTPUT = Path("Model Images/precision_recall_combined_models.png")


def main():
    missing = [str(path) for path in (LOCAL_PR, INDUSTRIAL_PR) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing PR curve image(s): " + ", ".join(missing))

    local_img = Image.open(LOCAL_PR).convert("RGB")
    industrial_img = Image.open(INDUSTRIAL_PR).convert("RGB")

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.6), dpi=180)
    panels = [
        (axes[0], local_img, "(a) Local / Residential ResNet50 classifier"),
        (axes[1], industrial_img, "(b) Industrial Faster R-CNN detector"),
    ]

    for ax, img, title in panels:
        ax.imshow(img)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.axis("off")

    fig.suptitle("Precision-Recall Curve Comparison for Both Models", fontsize=15, fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.025,
        "Local curve uses classifier probabilities; Industrial curve uses detector box matching at IoU=0.50 on a 60-image validation subset.",
        ha="center",
        fontsize=9,
        color="#334155",
    )
    fig.tight_layout(rect=[0.015, 0.055, 0.985, 0.94])

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {OUTPUT}")


if __name__ == "__main__":
    main()
