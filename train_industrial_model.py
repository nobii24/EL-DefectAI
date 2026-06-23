import copy
import os
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, models, transforms

from model_utils import FC_HIDDEN


DATASET_DIR = "dataset/Industrial Dataset"
MODEL_SAVE = "industrial_model.pth"
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_EPOCHS = 35
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 2e-4
EARLY_STOP = 8
VAL_RATIO = 0.2
BACKBONE = "resnet50"
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class IndustrialTrainDataset(Dataset):
    def __init__(self, base_dataset, indices, train_transform, nondefect_extra_transform):
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.train_transform = train_transform
        self.nondefect_extra_transform = nondefect_extra_transform
        self.class_to_idx = base_dataset.class_to_idx
        self.nondefect_idx = self.class_to_idx.get("Non-Defect")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        sample_idx = self.indices[item]
        path, label = self.base_dataset.samples[sample_idx]
        img = Image.open(path).convert("RGB")
        if label == self.nondefect_idx:
            img = self.nondefect_extra_transform(img)
        return self.train_transform(img), label


class AddGaussianNoise:
    def __init__(self, sigma=(0.01, 0.045), p=0.65):
        self.sigma = sigma
        self.p = p

    def __call__(self, tensor):
        if random.random() > self.p:
            return tensor
        sigma = random.uniform(*self.sigma)
        return torch.clamp(tensor + torch.randn_like(tensor) * sigma, 0.0, 1.0)


class RandomBlur:
    def __init__(self, radius=(0.3, 1.3), p=0.55):
        self.radius = radius
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(*self.radius)))


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stratified_split(dataset, val_ratio):
    by_class = {}
    for idx, (_, label) in enumerate(dataset.samples):
        by_class.setdefault(label, []).append(idx)

    train_idx, val_idx = [], []
    rng = random.Random(SEED)
    for label, indices in by_class.items():
        rng.shuffle(indices)
        cut = max(1, int(len(indices) * val_ratio))
        val_idx.extend(indices[:cut])
        train_idx.extend(indices[cut:])
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def build_transforms():
    nondefect_extra = transforms.Compose([
        transforms.RandomApply([transforms.ColorJitter(brightness=0.35, contrast=0.25)], p=0.85),
        RandomBlur(),
    ])
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.18),
        transforms.ToTensor(),
        AddGaussianNoise(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.12),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_transform, val_transform, nondefect_extra


def load_data():
    dataset_root = Path(DATASET_DIR)
    if not dataset_root.exists():
        raise FileNotFoundError(f"Industrial dataset not found: {DATASET_DIR}")

    base = datasets.ImageFolder(DATASET_DIR)
    train_idx, val_idx = stratified_split(base, VAL_RATIO)
    train_transform, val_transform, nondefect_extra = build_transforms()
    train_ds = IndustrialTrainDataset(base, train_idx, train_transform, nondefect_extra)
    val_base = datasets.ImageFolder(DATASET_DIR, transform=val_transform)
    val_ds = Subset(val_base, val_idx)

    loaders = {
        "train": DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=4, pin_memory=True),
        "val": DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=4, pin_memory=True),
    }
    sizes = {"train": len(train_ds), "val": len(val_ds)}
    class_counts = {cls: 0 for cls in base.classes}
    for _, label in base.samples:
        class_counts[base.classes[label]] += 1

    print(f"[INFO] Device       : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"[INFO] GPU          : {torch.cuda.get_device_name(0)}")
    print(f"[INFO] Classes      : {base.classes}")
    print(f"[INFO] Class counts : {class_counts}")
    print(f"[INFO] Train / Val  : {sizes['train']} / {sizes['val']}")
    return loaders, sizes, base.classes, class_counts


def build_model(num_classes):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.layer4.parameters():
        param.requires_grad = True
    in_f = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_f, FC_HIDDEN),
        nn.ReLU(),
        nn.Linear(FC_HIDDEN, num_classes),
    )
    model.to(DEVICE)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Trainable    : {trainable:,} / {total:,} ({trainable / total * 100:.1f}%)")
    return model


def make_class_weights(class_names):
    weights = []
    for name in class_names:
        weights.append(3.0 if name == "Non-Defect" else 1.0)
    print(f"[INFO] Loss weights : {dict(zip(class_names, weights))}")
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def train_model(model, loaders, sizes, criterion, optimizer, scheduler):
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
    best_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    no_improve = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(NUM_EPOCHS):
        t0 = time.time()
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS} {'-' * 42}")
        for phase in ("train", "val"):
            model.train() if phase == "train" else model.eval()
            running_loss = 0.0
            running_correct = 0

            for inputs, labels in loaders[phase]:
                inputs = inputs.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with torch.set_grad_enabled(phase == "train"):
                    with torch.cuda.amp.autocast(enabled=DEVICE.type == "cuda"):
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                    preds = outputs.argmax(dim=1)

                    if phase == "train":
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()

                running_loss += loss.item() * inputs.size(0)
                running_correct += (preds == labels).sum().item()

            epoch_loss = running_loss / sizes[phase]
            epoch_acc = running_correct / sizes[phase]
            history[f"{phase}_loss"].append(epoch_loss)
            history[f"{phase}_acc"].append(epoch_acc)
            print(f"  {phase:5s} -> loss {epoch_loss:.4f} | acc {epoch_acc * 100:.2f}%")

            if phase == "val":
                scheduler.step(epoch_loss)
                print(f"  LR    -> {optimizer.param_groups[0]['lr']:.2e}")
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_wts = copy.deepcopy(model.state_dict())
                    no_improve = 0
                    torch.save({
                        "model_state_dict": model.state_dict(),
                        "class_names": loaders["train"].dataset.base_dataset.classes,
                        "img_size": IMG_SIZE,
                        "backbone": BACKBONE,
                        "num_classes": len(loaders["train"].dataset.base_dataset.classes),
                        "best_acc": best_acc,
                        "fc_hidden": FC_HIDDEN,
                        "pipeline": "Industrial",
                        "dataset_dir": DATASET_DIR,
                        "class_weights": [1.0 if c == "Defect" else 3.0 for c in loaders["train"].dataset.base_dataset.classes],
                        "augmentation": "Non-Defect: gaussian noise, blur, brightness/contrast jitter",
                    }, MODEL_SAVE)
                    print(f"  [SAVE] Best industrial model ({best_acc * 100:.2f}%)")
                else:
                    no_improve += 1
                    print(f"  No improvement ({no_improve}/{EARLY_STOP})")

        elapsed = time.time() - t0
        print(f"  Time  -> {elapsed:.0f}s | remaining ~= {elapsed * (NUM_EPOCHS - epoch - 1) / 60:.1f} min")
        if best_acc >= 0.85 and no_improve >= 3:
            print("[STOP] Target accuracy reached and stable.")
            break
        if no_improve >= EARLY_STOP:
            print(f"[STOP] Early stopping at epoch {epoch + 1}.")
            break

    model.load_state_dict(best_wts)
    print(f"\n[INFO] Best validation accuracy: {best_acc * 100:.2f}%")
    return model, history, best_acc


def plot_history(history):
    os.makedirs("Model Images", exist_ok=True)
    epochs = range(1, len(history["train_acc"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    fig.patch.set_facecolor("#0a0a0f")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0d0d1c")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#2a2a4a")

    ax1.plot(epochs, [a * 100 for a in history["train_acc"]], "o-", color="#38bdf8", label="Train")
    ax1.plot(epochs, [a * 100 for a in history["val_acc"]], "o-", color="#fb7185", label="Val")
    ax1.set_title("Industrial Accuracy (%)", color="white")
    ax1.set_xlabel("Epoch", color="white")
    ax1.grid(True, alpha=0.2)
    ax1.legend()

    ax2.plot(epochs, history["train_loss"], "o-", color="#38bdf8", label="Train")
    ax2.plot(epochs, history["val_loss"], "o-", color="#fb7185", label="Val")
    ax2.set_title("Industrial Loss", color="white")
    ax2.set_xlabel("Epoch", color="white")
    ax2.grid(True, alpha=0.2)
    ax2.legend()

    out = "Model Images/industrial_resnet50_curves.png"
    plt.tight_layout()
    plt.savefig(out, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"[INFO] Curves saved -> {out}")


if __name__ == "__main__":
    seed_everything(SEED)
    print("\n" + "=" * 58)
    print("  INDUSTRIAL MODEL TRAINING - weighted loss + Non-Defect augmentation")
    print("=" * 58 + "\n")
    loaders, sizes, class_names, _ = load_data()
    model = build_model(len(class_names))
    criterion = nn.CrossEntropyLoss(weight=make_class_weights(class_names))
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-7,
    )
    t0 = time.time()
    _, history, _ = train_model(model, loaders, sizes, criterion, optimizer, scheduler)
    print(f"[INFO] Total time: {(time.time() - t0) / 60:.1f} min")
    print(f"[INFO] Model saved -> {MODEL_SAVE}")
    plot_history(history)
