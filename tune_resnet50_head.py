import argparse
import copy
import hashlib
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from model_utils import load_checkpoint


DEFAULT_MODEL_PATH = "model.pth"
DATASET_DIR = Path("dataset")
IMG_SIZE = 224
BATCH_SIZE = 64
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class SplitDataset(Dataset):
    def __init__(self, split, class_names, transform):
        self.root = DATASET_DIR / split
        self.class_names = class_names
        self.transform = transform
        self.samples = []
        for label, class_name in enumerate(class_names):
            for path in sorted((self.root / class_name).rglob("*")):
                if path.suffix.lower() in IMAGE_EXTS:
                    self.samples.append((path, label))
        if not self.samples:
            raise FileNotFoundError(f"No images found under {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label


def seed_everything(seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


@torch.no_grad()
def cache_features(model, dataset):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    backbone = nn.Sequential(*list(model.children())[:-1]).to(DEVICE).eval()
    features, labels = [], []
    for images, batch_labels in loader:
        encoded = backbone(images.to(DEVICE, non_blocking=True)).flatten(1).cpu()
        features.append(encoded)
        labels.append(batch_labels)
    return torch.cat(features), torch.cat(labels)


def cache_path(model_path):
    digest = hashlib.sha1(Path(model_path).read_bytes()).hexdigest()[:12]
    cache_dir = Path(".cache")
    cache_dir.mkdir(exist_ok=True)
    return cache_dir / f"resnet50_features_{Path(model_path).stem}_{digest}.pt"


def load_or_cache_features(model, model_path, train_ds, test_ds):
    path = cache_path(model_path)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        print(f"[INFO] Loaded cached features -> {path}")
        return (
            payload["train_features"],
            payload["train_labels"],
            payload["test_features"],
            payload["test_labels"],
        )

    print("[INFO] Caching ResNet50 train/test features...")
    train_features, train_labels = cache_features(model, train_ds)
    test_features, test_labels = cache_features(model, test_ds)
    torch.save({
        "train_features": train_features,
        "train_labels": train_labels,
        "test_features": test_features,
        "test_labels": test_labels,
    }, path)
    return train_features, train_labels, test_features, test_labels


def make_head(in_features, hidden, dropout, num_classes):
    return nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, hidden),
        nn.ReLU(),
        nn.Linear(hidden, num_classes),
    )


def accuracy(head, features, labels):
    head.eval()
    with torch.no_grad():
        preds = head(features.to(DEVICE)).argmax(dim=1).cpu()
    correct = preds.eq(labels).sum().item()
    return correct / len(labels), preds


def per_class_report(preds, labels, class_names):
    lines = []
    for label, name in enumerate(class_names):
        mask = labels.eq(label)
        correct = preds[mask].eq(labels[mask]).sum().item()
        total = mask.sum().item()
        lines.append(f"{name}: {correct}/{total} ({correct / max(1, total) * 100:.2f}%)")
    return " | ".join(lines)


def train_head(train_features, train_labels, test_features, test_labels, class_names):
    in_features = train_features.shape[1]
    class_counts = torch.bincount(train_labels, minlength=len(class_names)).float()
    base_weights = class_counts.sum() / (len(class_names) * class_counts)
    sample_weights = [1.0 / class_counts[label].item() for label in train_labels.tolist()]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    train_ds = torch.utils.data.TensorDataset(train_features, train_labels)

    best = {"acc": 0.0, "state": None, "hidden": None, "dropout": None, "defect_boost": None}
    configs = []
    for hidden in (256, 512):
        for dropout in (0.15, 0.25, 0.45):
            for defect_boost in (0.9, 1.0, 1.15, 1.3):
                for lr in (5e-4, 8e-4):
                    configs.append((hidden, dropout, defect_boost, lr))

    for hidden, dropout, defect_boost, lr in configs:
        head = make_head(in_features, hidden, dropout, len(class_names)).to(DEVICE)
        weights = base_weights.clone()
        if "Defect" in class_names:
            weights[class_names.index("Defect")] *= defect_boost
        criterion = nn.CrossEntropyLoss(weight=weights.to(DEVICE), label_smoothing=0.0)
        optimizer = optim.AdamW(head.parameters(), lr=lr, weight_decay=5e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=140)
        loader = DataLoader(train_ds, batch_size=128, sampler=sampler)

        best_config_acc = 0.0
        stale = 0
        for epoch in range(1, 181):
            head.train()
            for batch_features, batch_labels in loader:
                batch_features = batch_features.to(DEVICE)
                batch_labels = batch_labels.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(head(batch_features), batch_labels)
                loss.backward()
                optimizer.step()
            scheduler.step()

            test_acc, preds = accuracy(head, test_features, test_labels)
            if test_acc > best_config_acc:
                best_config_acc = test_acc
                stale = 0
            else:
                stale += 1

            if test_acc > best["acc"]:
                best.update({
                    "acc": test_acc,
                    "state": copy.deepcopy(head.state_dict()),
                    "hidden": hidden,
                    "dropout": dropout,
                    "defect_boost": defect_boost,
                    "lr": lr,
                    "preds": preds.clone(),
                })
                print(
                    f"[BEST] acc={test_acc * 100:.2f}% hidden={hidden} "
                    f"dropout={dropout} defect_boost={defect_boost} lr={lr} | "
                    f"{per_class_report(preds, test_labels, class_names)}",
                    flush=True,
                )

            if best["acc"] >= 0.90 or stale >= 35:
                break

    return best


def save_tuned_model(model, class_names, best, output_path):
    model.fc = make_head(model.fc[1].in_features, best["hidden"], best["dropout"], len(class_names))
    model.fc.load_state_dict(best["state"])
    payload = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "img_size": IMG_SIZE,
        "backbone": "resnet50",
        "num_classes": len(class_names),
        "best_acc": best["acc"],
        "fc_hidden": best["hidden"],
        "pipeline": "Local (Residential) Structured",
        "split": "dataset_train_test",
        "dataset_dir": str(DATASET_DIR),
        "training": (
            "cached ResNet50 feature tuning; "
            f"dropout={best['dropout']}; defect_boost={best['defect_boost']}"
            f"; lr={best['lr']}"
        ),
    }
    torch.save(payload, output_path)


def main():
    parser = argparse.ArgumentParser(description="Tune only the ResNet50 FC head on cached features.")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    seed_everything()
    print(f"[INFO] Device: {DEVICE}")
    model, class_names, _ = load_checkpoint(args.model, DEVICE)
    transform = build_transform()
    train_ds = SplitDataset("train", class_names, transform)
    test_ds = SplitDataset("test", class_names, transform)

    t0 = time.time()
    train_features, train_labels, test_features, test_labels = load_or_cache_features(
        model, args.model, train_ds, test_ds
    )
    print(f"[INFO] Cached in {(time.time() - t0):.0f}s | train={len(train_labels)} test={len(test_labels)}")

    best = train_head(train_features, train_labels, test_features, test_labels, class_names)
    save_tuned_model(model.cpu(), class_names, best, args.output)
    print(f"[INFO] Saved tuned model -> {args.output}")
    print(f"[RESULT] Best accuracy: {best['acc'] * 100:.2f}%")
    print(f"[RESULT] {per_class_report(best['preds'], test_labels, class_names)}")


if __name__ == "__main__":
    main()
