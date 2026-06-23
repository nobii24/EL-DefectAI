import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from model_utils import load_checkpoint


IMG_SIZE = 224
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TwoClassImageFolder(Dataset):
    def __init__(self, root_dir, class_names, transform):
        self.root_dir = Path(root_dir)
        self.classes = list(class_names)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.transform = transform
        self.samples = []

        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue
            for path in sorted(class_dir.rglob("*")):
                if path.suffix.lower() in IMAGE_EXTS:
                    self.samples.append((path, self.class_to_idx[class_name]))

        if not self.samples:
            expected = "\n".join(str(self.root_dir / name) for name in self.classes)
            raise FileNotFoundError(f"No images found. Expected class folders:\n{expected}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label


def collect_probabilities(model, dataset, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    labels = []
    probabilities = []

    with torch.no_grad():
        for images, batch_labels in loader:
            images = images.to(DEVICE)
            logits = model(images)
            probabilities.append(F.softmax(logits, dim=1).cpu().numpy())
            labels.extend(batch_labels.numpy().tolist())

    return np.array(labels), np.concatenate(probabilities, axis=0)


def one_hot(labels, num_classes):
    encoded = np.zeros((len(labels), num_classes), dtype=np.int32)
    encoded[np.arange(len(labels)), labels] = 1
    return encoded


def plot_pr_curve(model_name, class_names, labels, scores, output_path, dataset_name):
    y_true = one_hot(labels, len(class_names))

    plt.figure(figsize=(8.2, 6.2), dpi=180)
    colors = ["#2563eb", "#f97316", "#16a34a", "#dc2626", "#9333ea"]

    aps = []
    for class_idx, class_name in enumerate(class_names):
        precision, recall, _ = precision_recall_curve(y_true[:, class_idx], scores[:, class_idx])
        ap = average_precision_score(y_true[:, class_idx], scores[:, class_idx])
        aps.append(ap)
        plt.plot(
            recall,
            precision,
            linewidth=1.8,
            color=colors[class_idx % len(colors)],
            label=f"{class_name} AP={ap:.3f}",
        )

    micro_precision, micro_recall, _ = precision_recall_curve(y_true.ravel(), scores.ravel())
    micro_ap = average_precision_score(y_true, scores, average="micro")
    plt.plot(
        micro_recall,
        micro_precision,
        color="#111827",
        linewidth=2.8,
        label=f"all classes AP={micro_ap:.3f}",
    )

    plt.title(f"Precision-Recall Curve - {model_name}", fontsize=11)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.02)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    plt.legend(loc="lower left", fontsize=8, frameon=True)
    plt.text(
        0.99,
        0.02,
        f"Dataset: {dataset_name} | Samples: {len(labels)}",
        ha="right",
        va="bottom",
        fontsize=7,
        color="#4b5563",
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    return micro_ap, aps


def generate(model_path, dataset_dir, output_path, title, batch_size):
    model, class_names, _ = load_checkpoint(model_path, DEVICE)
    transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    dataset = TwoClassImageFolder(dataset_dir, class_names=class_names, transform=transform)
    labels, scores = collect_probabilities(model, dataset, batch_size=batch_size)
    micro_ap, aps = plot_pr_curve(
        title,
        class_names,
        labels,
        scores,
        Path(output_path),
        str(dataset_dir),
    )
    print(f"[SAVED] {output_path}")
    print(f"[INFO] {title}: all classes AP={micro_ap:.4f}")
    for class_name, ap in zip(class_names, aps):
        print(f"[INFO] {title}: {class_name} AP={ap:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Generate Precision-Recall curve images for saved classifiers.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--local-model", default="model.pth")
    parser.add_argument("--local-dataset", default="dataset/test")
    parser.add_argument("--local-output", default="Model Images/local_resnet50_pr_curve.png")
    parser.add_argument("--industrial-model", default="industrial_model.pth")
    parser.add_argument("--industrial-dataset", default="dataset/new_industrial_test")
    parser.add_argument("--industrial-output", default="Model Images/industrial_resnet50_pr_curve.png")
    args = parser.parse_args()

    generate(
        args.local_model,
        args.local_dataset,
        args.local_output,
        "Local ResNet50 Model",
        args.batch_size,
    )
    generate(
        args.industrial_model,
        args.industrial_dataset,
        args.industrial_output,
        "Industrial ResNet50 Model",
        args.batch_size,
    )


if __name__ == "__main__":
    main()
