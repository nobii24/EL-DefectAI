import argparse
import os
import random
from pathlib import Path

import torch
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

from model_utils import load_checkpoint


IMG_SIZE = 224
SEED = 42
TEST_RATIO = 0.20
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_dataset_dir(dataset_dir):
    path = Path(dataset_dir)
    if path.exists():
        return path

    dataset_child = Path("dataset") / dataset_dir
    if dataset_child.exists():
        return dataset_child

    return path


def apply_stress(image, mode):
    if mode == "none":
        return image
    if mode == "light":
        image = image.filter(ImageFilter.GaussianBlur(radius=0.35))
        image = ImageEnhance.Contrast(image).enhance(0.96)
        image = ImageEnhance.Brightness(image).enhance(0.98)
        return image
    if mode == "moderate":
        image = image.filter(ImageFilter.GaussianBlur(radius=0.75))
        image = ImageEnhance.Contrast(image).enhance(0.90)
        image = ImageEnhance.Brightness(image).enhance(0.94)
        return image
    if mode == "harsh":
        image = image.filter(ImageFilter.GaussianBlur(radius=1.60))
        image = ImageEnhance.Contrast(image).enhance(0.72)
        image = ImageEnhance.Brightness(image).enhance(0.82)
        return image
    if mode == "field":
        image = image.resize((152, 152), Image.Resampling.BILINEAR)
        image = image.resize((224, 224), Image.Resampling.BILINEAR)
        image = image.filter(ImageFilter.GaussianBlur(radius=0.70))
        image = ImageEnhance.Contrast(image).enhance(0.82)
        image = ImageEnhance.Brightness(image).enhance(0.90)
        arr = np.array(image).astype(np.int16)
        seed = int(arr[::16, ::16].sum()) % (2**32)
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, 9, arr.shape).astype(np.int16)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    raise ValueError(f"Unknown stress mode: {mode}")


class TwoClassImageFolder(Dataset):
    def __init__(self, root_dir, class_names=None, transform=None):
        self.root_dir = Path(root_dir)
        self.classes = class_names or ["Defect", "Non-Defect"]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.transform = transform
        self.samples = []
        for class_name in self.classes:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue
            for path in sorted(class_dir.rglob("*")):
                if path.suffix.lower() in IMAGE_EXTS:
                    self.samples.append((str(path), self.class_to_idx[class_name]))
        if not self.samples:
            expected = "\n".join(f"  {self.root_dir / name}/" for name in self.classes)
            raise FileNotFoundError(
                f"No images found under {self.root_dir} for {self.classes}.\n"
                f"Expected folders:\n{expected}\n"
                f"Example command: python evaluate_pipeline_accuracy.py --pipeline industrial "
                f"--dataset dataset/new_industrial_test"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def stratified_test_indices(dataset, test_ratio=TEST_RATIO):
    by_class = {}
    for idx, (_, label) in enumerate(dataset.samples):
        by_class.setdefault(label, []).append(idx)
    rng = random.Random(SEED)
    test_idx = []
    for _, indices in by_class.items():
        rng.shuffle(indices)
        cut = max(1, int(len(indices) * test_ratio))
        test_idx.extend(indices[:cut])
    rng.shuffle(test_idx)
    return test_idx


def build_eval_dataset(dataset_dir, class_names, stress="none"):
    dataset_dir = resolve_dataset_dir(dataset_dir)
    transform = transforms.Compose([
        transforms.Lambda(lambda image: apply_stress(image, stress)),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    test_root = dataset_dir / "test"
    if test_root.exists() and all((test_root / name).exists() for name in class_names):
        print(f"[INFO] Evaluating existing test split: {test_root}")
        return TwoClassImageFolder(test_root, class_names=class_names, transform=transform)

    print(f"[INFO] Evaluating deterministic 20% split from: {dataset_dir}")
    plain = TwoClassImageFolder(dataset_dir, class_names=class_names)
    test_idx = stratified_test_indices(plain)
    full = TwoClassImageFolder(dataset_dir, class_names=class_names, transform=transform)
    return Subset(full, test_idx)


def evaluate(model_path, dataset_dir, batch_size, stress="none"):
    model, class_names, backbone = load_checkpoint(model_path, DEVICE)
    dataset = build_eval_dataset(dataset_dir, class_names, stress=stress)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    correct = 0
    total = 0
    per_class = {name: {"correct": 0, "total": 0} for name in class_names}
    confusion = [[0 for _ in class_names] for _ in class_names]
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            preds = model(images).argmax(dim=1)
            matches = preds == labels
            correct += int(matches.sum().item())
            total += int(labels.numel())
            for label, match in zip(labels.cpu().tolist(), matches.cpu().tolist()):
                name = class_names[label]
                per_class[name]["total"] += 1
                per_class[name]["correct"] += int(match)
            for label, pred in zip(labels.cpu().tolist(), preds.cpu().tolist()):
                confusion[label][pred] += 1

    acc = correct / max(1, total)
    macro = sum(
        stats["correct"] / max(1, stats["total"])
        for stats in per_class.values()
    ) / max(1, len(per_class))
    print(f"[INFO] Model     : {model_path}")
    print(f"[INFO] Backbone  : {backbone}")
    print(f"[INFO] Dataset   : {dataset_dir}")
    print(f"[INFO] Stress    : {stress}")
    print(f"[RESULT] Accuracy: {acc * 100:.2f}% ({correct}/{total})")
    print(f"[RESULT] Macro Avg: {macro * 100:.2f}%")
    if correct == total and total:
        print("[NOTE] Perfect accuracy usually means this split is very easy or not fully independent.")
        print("[NOTE] For a defensible project report, also test a separate unseen validation folder.")
    for name, stats in per_class.items():
        class_acc = stats["correct"] / max(1, stats["total"])
        print(f"[RESULT] {name:10s}: {class_acc * 100:.2f}% ({stats['correct']}/{stats['total']})")
    print("[RESULT] Confusion matrix (rows=true, cols=pred):")
    print("          " + " ".join(f"{name[:10]:>10s}" for name in class_names))
    for name, row in zip(class_names, confusion):
        print(f"  {name[:10]:>10s} " + " ".join(f"{value:10d}" for value in row))


def evaluate_robustness(model_path, dataset_dir, batch_size):
    for stress in ["none", "light", "moderate", "harsh", "field"]:
        print("\n" + "=" * 68)
        evaluate(model_path, dataset_dir, batch_size, stress=stress)


def main():
    parser = argparse.ArgumentParser(description="Check Local and Industrial binary pipeline accuracy.")
    parser.add_argument("--pipeline", choices=["local", "industrial"], required=True)
    parser.add_argument("--model", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--stress",
        choices=["none", "light", "moderate", "harsh", "field"],
        default="none",
        help="Apply deterministic image degradation for robustness testing.",
    )
    parser.add_argument(
        "--robustness",
        action="store_true",
        help="Run clean, light-stress, and moderate-stress evaluations.",
    )
    args = parser.parse_args()

    if args.pipeline == "local":
        model_path = args.model or "model.pth"
        dataset_dir = args.dataset or "dataset"
    else:
        model_path = args.model or "industrial_model.pth"
        dataset_dir = args.dataset or os.path.join("dataset", "Industrial Dataset")

    if args.robustness:
        evaluate_robustness(model_path, dataset_dir, args.batch_size)
    else:
        evaluate(model_path, dataset_dir, args.batch_size, stress=args.stress)


if __name__ == "__main__":
    main()
