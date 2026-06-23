import argparse
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from model_utils import load_checkpoint

# ══════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════
MODEL_PATH  = "model.pth"
DATASET_DIR = "dataset"
RESULTS_DIR = "Results"
IMG_SIZE    = 224
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_COLORS = {
    "Defect"    : (255, 60,  60),
    "Non-Defect": (60,  200, 60),
}


# ══════════════════════════════════════════════════════════
#  PREPROCESSING
# ══════════════════════════════════════════════════════════
from torchvision import transforms
preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

def load_image(image_path):
    img_pil = Image.open(image_path).convert("RGB")
    tensor  = preprocess(img_pil).unsqueeze(0).to(DEVICE)
    return img_pil, tensor


# ══════════════════════════════════════════════════════════
#  GRAD-CAM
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
        probs    = F.softmax(output, dim=1)[0]
        pred_idx = output.argmax(dim=1).item()
        output[0, pred_idx].backward()
        weights  = self.gradients.mean(dim=(2,3), keepdim=True)
        cam      = (weights * self.activations).sum(dim=1).squeeze()
        cam      = F.relu(torch.tensor(cam.cpu().numpy())).numpy()
        cam      = cam - cam.min()
        if cam.max() > 0: cam /= cam.max()
        return cam, pred_idx, probs.cpu().detach().numpy()


def apply_heatmap(pil_image, cam):
    w, h     = pil_image.size
    orig     = np.array(pil_image)
    cam_r    = cv2.resize(cam, (w, h))
    heat     = cv2.applyColorMap((cam_r*255).astype(np.uint8), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (0.55*orig + 0.45*heat_rgb).astype(np.uint8)


# ══════════════════════════════════════════════════════════
#  VISUALIZE
# ══════════════════════════════════════════════════════════
def visualize(pil_image, overlay, class_names, pred_idx, probs, image_path):
    label      = class_names[pred_idx]
    confidence = probs[pred_idx] * 100
    color      = CLASS_COLORS.get(label, (200,200,200))
    color_norm = tuple(c/255 for c in color)

    fig = plt.figure(figsize=(14, 5))
    fig.patch.set_facecolor("#0a0a0f")
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.3)

    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(pil_image)
    ax1.set_title("Original Image", color="white", fontsize=11, pad=8)
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[1])
    ax2.imshow(overlay)
    ax2.set_title("Grad-CAM Heatmap", color="white", fontsize=11, pad=8)
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[2])
    ax3.set_facecolor("#0d0d1c"); ax3.axis("off")
    ax3.text(0.5, 0.82, "PREDICTION", ha="center", transform=ax3.transAxes,
             color="#555570", fontsize=9)
    ax3.text(0.5, 0.70, label, ha="center", transform=ax3.transAxes,
             color=color_norm, fontsize=18, fontweight="bold")
    ax3.text(0.5, 0.56, f"Confidence: {confidence:.1f}%",
             ha="center", transform=ax3.transAxes, color="white", fontsize=10)
    bar_bg = plt.Rectangle((0.05,0.44), 0.90, 0.06,
                            transform=ax3.transAxes, color="#1e1e2e", clip_on=False)
    bar_fg = plt.Rectangle((0.05,0.44), 0.90*probs[pred_idx], 0.06,
                            transform=ax3.transAxes, color=color_norm, clip_on=False)
    ax3.add_patch(bar_bg); ax3.add_patch(bar_fg)
    ax3.text(0.5, 0.32,
             f"{class_names[0]}: {probs[0]*100:.1f}%\n"
             f"{class_names[1]}: {probs[1]*100:.1f}%",
             ha="center", transform=ax3.transAxes,
             color="#9090b8", fontsize=9, linespacing=1.8)
    ax3.text(0.5, 0.10, Path(image_path).name,
             ha="center", transform=ax3.transAxes, color="#333350", fontsize=7)

    plt.suptitle("Solar Cell Defect Detection — Grad-CAM",
                 color="white", fontsize=13, y=1.01)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"{Path(image_path).stem}.png")
    plt.savefig(out_path, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"[INFO] Saved → {out_path}")
    plt.show()


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str)
    group.add_argument("--auto",  action="store_true")
    args = parser.parse_args()

    if args.auto:
        test_root  = Path(DATASET_DIR) / "test"
        all_images = list(test_root.rglob("*.png")) + \
                     list(test_root.rglob("*.jpg"))
        image_path = str(random.choice(all_images))
        print(f"[INFO] Auto-selected: {image_path}")
    else:
        image_path = args.image

    # Auto-loads correct head from checkpoint
    model, class_names, _ = load_checkpoint(MODEL_PATH, DEVICE)
    pil_image, tensor     = load_image(image_path)

    gradcam              = GradCAM(model)
    cam, pred_idx, probs = gradcam.generate(tensor)

    print(f"[INFO] Prediction : {class_names[pred_idx]}")
    print(f"[INFO] Confidence : {probs[pred_idx]*100:.2f}%")
    for i, cls in enumerate(class_names):
        print(f"[INFO] {cls:12s}: {probs[i]*100:.2f}%")

    overlay = apply_heatmap(pil_image, cam)
    visualize(pil_image, overlay, class_names, pred_idx, probs, image_path)


if __name__ == "__main__":
    main()
