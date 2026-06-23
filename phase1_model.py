import copy, os, random, time
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt

from model_utils import FC_HIDDEN

# ══════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════
DATASET_DIR   = "dataset"
MODEL_SAVE    = "model.pth"
NUM_CLASSES   = 2
IMG_SIZE      = 224
BATCH_SIZE    = 32
NUM_EPOCHS    = 16
HEAD_LR       = 2e-4
BACKBONE_LR   = 2e-5
WEIGHT_DECAY  = 1e-4
EARLY_STOP    = 10
BACKBONE      = "resnet50"
TEST_RATIO    = 0.20
SEED          = 42
IMAGE_EXTS    = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device : {DEVICE}")
if DEVICE.type == "cuda":
    print(f"[INFO] GPU    : {torch.cuda.get_device_name(0)}")


# ══════════════════════════════════════════════════════════
#  1. TRANSFORMS
# ══════════════════════════════════════════════════════════
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

data_transforms = {
    "train": transforms.Compose([
        transforms.Resize((280, 280)),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.78, 1.0), ratio=(0.92, 1.08)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.28, contrast=0.32, saturation=0.08),
        ], p=0.85),
        transforms.RandomGrayscale(p=0.08),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.18, scale=(0.01, 0.06), ratio=(0.3, 3.3)),
    ]),
    "test": transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]),
}


# ══════════════════════════════════════════════════════════
#  2. LOAD DATASETS
# ══════════════════════════════════════════════════════════
def _has_root_class_dirs(dataset_dir):
    return all(os.path.isdir(os.path.join(dataset_dir, name)) for name in ("Defect", "Non-Defect"))


def _has_explicit_split(dataset_dir):
    return all(
        os.path.isdir(os.path.join(dataset_dir, split, name))
        for split in ("train", "test")
        for name in ("Defect", "Non-Defect")
    )


class TwoClassImageFolder(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = ["Defect", "Non-Defect"]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
        self.samples = []
        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name)
            for current_root, _, files in os.walk(class_dir):
                for filename in sorted(files):
                    if os.path.splitext(filename)[1].lower() in IMAGE_EXTS:
                        self.samples.append((os.path.join(current_root, filename), self.class_to_idx[class_name]))
        if not self.samples:
            raise FileNotFoundError(f"No images found in {root_dir}/Defect and {root_dir}/Non-Defect")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def _stratified_indices(dataset, test_ratio=TEST_RATIO):
    by_class = {}
    for idx, (_, label) in enumerate(dataset.samples):
        by_class.setdefault(label, []).append(idx)

    rng = random.Random(SEED)
    train_idx, test_idx = [], []
    for _, indices in by_class.items():
        rng.shuffle(indices)
        cut = max(1, int(len(indices) * test_ratio))
        test_idx.extend(indices[:cut])
        train_idx.extend(indices[cut:])
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def load_datasets(dataset_dir):
    image_datasets, dataloaders, dataset_sizes = {}, {}, {}

    if _has_explicit_split(dataset_dir):
        for split in ("train", "test"):
            path = os.path.join(dataset_dir, split)
            image_datasets[split] = datasets.ImageFolder(
                path, transform=data_transforms[split])
        class_names = image_datasets["train"].classes
        print("[INFO] Split mode: existing dataset/train + dataset/test folders")
    elif _has_root_class_dirs(dataset_dir):
        base_plain = TwoClassImageFolder(dataset_dir)
        train_idx, test_idx = _stratified_indices(base_plain)
        train_base = TwoClassImageFolder(dataset_dir, transform=data_transforms["train"])
        test_base = TwoClassImageFolder(dataset_dir, transform=data_transforms["test"])
        image_datasets["train"] = Subset(train_base, train_idx)
        image_datasets["test"] = Subset(test_base, test_idx)
        class_names = base_plain.classes
        print("[INFO] Split mode: auto 80/20 from dataset/Defect + dataset/Non-Defect")

    train_labels = [label for _, label in image_datasets["train"].samples]
    class_counts = torch.bincount(torch.tensor(train_labels), minlength=len(class_names)).float()
    sample_weights = [1.0 / class_counts[label].item() for label in train_labels]
    train_sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    for split in ("train", "test"):
        dataloaders[split] = DataLoader(
            image_datasets[split],
            batch_size=BATCH_SIZE,
            shuffle=False if split == "train" else False,
            sampler=train_sampler if split == "train" else None,
            num_workers=4, pin_memory=True,
        )
        dataset_sizes[split] = len(image_datasets[split])
    print(f"[INFO] Classes   : {class_names}")
    print(f"[INFO] Counts    : {dict(zip(class_names, class_counts.int().tolist()))}")
    print(f"[INFO] Train imgs: {dataset_sizes['train']}")
    print(f"[INFO] Test  imgs: {dataset_sizes['test']}")
    return dataloaders, dataset_sizes, class_names


def get_dataset_classes(dataset):
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    return dataset.classes


# ══════════════════════════════════════════════════════════
#  3. BUILD MODEL — warm-started fine-tuning
# ══════════════════════════════════════════════════════════
def build_model(num_classes):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    in_f    = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_f, FC_HIDDEN),
        nn.ReLU(),
        nn.Linear(FC_HIDDEN, num_classes),
    )

    if os.path.exists(MODEL_SAVE):
        checkpoint = torch.load(MODEL_SAVE, map_location="cpu", weights_only=False)
        if checkpoint.get("num_classes") == num_classes:
            model.load_state_dict(checkpoint["model_state_dict"])
            print(f"[INFO] Warm start: loaded existing {MODEL_SAVE}")

    for param in model.parameters():
        param.requires_grad = False

    if DEVICE.type == "cuda":
        for param in model.layer3.parameters():
            param.requires_grad = True
        for param in model.layer4.parameters():
            param.requires_grad = True
        print("[INFO] Fine-tune mode: layer3 + layer4 + FC")
    else:
        print("[INFO] Fine-tune mode: FC head only (CPU-friendly)")
    for param in model.fc.parameters():
        param.requires_grad = True

    model = model.to(DEVICE)
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Trainable: {trainable:,} / {total:,}  "
          f"({trainable/total*100:.1f}%)")
    return model


# ══════════════════════════════════════════════════════════
#  4. TRAIN
# ══════════════════════════════════════════════════════════
def train_model(model, dataloaders, dataset_sizes,
                criterion, optimizer, scheduler, num_epochs):
    best_wts   = copy.deepcopy(model.state_dict())
    best_acc   = 0.0
    if os.path.exists(MODEL_SAVE):
        checkpoint = torch.load(MODEL_SAVE, map_location="cpu", weights_only=False)
        best_acc = float(checkpoint.get("best_acc", 0.0))
        print(f"[INFO] Existing checkpoint accuracy floor: {best_acc * 100:.2f}%")
    no_improve = 0
    history    = {"train_loss":[],"train_acc":[],"test_loss":[],"test_acc":[]}

    for epoch in range(num_epochs):
        t0 = time.time()
        print(f"\nEpoch {epoch+1}/{num_epochs}  {'─'*40}")

        for phase in ("train", "test"):
            model.train() if phase == "train" else model.eval()
            running_loss = running_correct = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(DEVICE, non_blocking=True)
                labels = labels.to(DEVICE, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss    = criterion(outputs, labels)
                    preds   = outputs.argmax(dim=1)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                running_loss    += loss.item() * inputs.size(0)
                running_correct += (preds == labels).sum().item()

            epoch_loss = running_loss    / dataset_sizes[phase]
            epoch_acc  = running_correct / dataset_sizes[phase]
            history[f"{phase}_loss"].append(epoch_loss)
            history[f"{phase}_acc"].append(epoch_acc)
            print(f"  {phase.capitalize():5s} → "
                  f"Loss: {epoch_loss:.4f}  Acc: {epoch_acc*100:.2f}%")

            if phase == "test":
                scheduler.step(epoch_loss)
                lr = optimizer.param_groups[0]["lr"]
                print(f"  LR    → {lr:.2e}")
                if epoch_acc > best_acc:
                    best_acc   = epoch_acc
                    best_wts   = copy.deepcopy(model.state_dict())
                    no_improve = 0
                    torch.save({
                        "model_state_dict": model.state_dict(),
                        "class_names"     : get_dataset_classes(dataloaders["train"].dataset),
                        "img_size"        : IMG_SIZE,
                        "backbone"        : BACKBONE,
                        "num_classes"     : len(get_dataset_classes(dataloaders["train"].dataset)),
                        "best_acc"        : best_acc,
                        "fc_hidden"       : FC_HIDDEN,
                        "pipeline"        : "Local (Residential) Structured",
                        "split"           : "dataset_train_test",
                        "dataset_dir"     : DATASET_DIR,
                        "training"        : "balanced sampler + weighted loss + layer3/layer4 fine-tune",
                    }, MODEL_SAVE)
                    print(f"  Best saved (acc={best_acc*100:.2f}%)")
                else:
                    no_improve += 1
                    print(f"  No improvement ({no_improve}/{EARLY_STOP})")

        elapsed = time.time() - t0
        print(f"  ⏱  {elapsed:.0f}s  |  "
              f"Est. remaining: {elapsed*(num_epochs-epoch-1)/60:.1f} min")

        if no_improve >= EARLY_STOP:
            print(f"\n[STOP] Early stopping at epoch {epoch+1}")
            break
        if best_acc >= 0.90 and no_improve >= 3:
            print(f"\n[STOP] Target accuracy reached and stable at {best_acc*100:.2f}%")
            break

    print(f"\n[INFO] Best test accuracy: {best_acc*100:.2f}%")
    model.load_state_dict(best_wts)
    return model, history


# ══════════════════════════════════════════════════════════
#  5. PLOT
# ══════════════════════════════════════════════════════════
def plot_history(history):
    epochs = range(1, len(history["train_acc"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    fig.patch.set_facecolor("#0a0a0f")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0d0d1c")
        ax.tick_params(colors="white")
        for s in ax.spines.values(): s.set_edgecolor("#2a2a4a")

    ax1.plot(epochs, [a*100 for a in history["train_acc"]],
             "o-", color="#7c7cff", label="Train", lw=2)
    ax1.plot(epochs, [a*100 for a in history["test_acc"]],
             "o-", color="#ff6b8a", label="Test", lw=2)
    ax1.set_title("Accuracy (%)", color="white")
    ax1.set_xlabel("Epoch", color="white")
    ax1.legend(); ax1.grid(True, alpha=0.2)

    ax2.plot(epochs, history["train_loss"],
             "o-", color="#7c7cff", label="Train", lw=2)
    ax2.plot(epochs, history["test_loss"],
             "o-", color="#ff6b8a", label="Test", lw=2)
    ax2.set_title("Loss", color="white")
    ax2.set_xlabel("Epoch", color="white")
    ax2.legend(); ax2.grid(True, alpha=0.2)

    plt.suptitle("Retrain v4 — balanced · layer3+layer4 · weighted",
                 color="white", fontsize=11)
    plt.tight_layout()
    os.makedirs("Model Images", exist_ok=True)
    out = f"Model Images/{BACKBONE}_v4_curves.png"
    plt.savefig(out, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"[INFO] Curves → {out}")
    plt.show()


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "═"*55)
    print("  RETRAIN v4 — balanced sampler · layer3+layer4")
    print("═"*55 + "\n")

    dataloaders, dataset_sizes, class_names = load_datasets(DATASET_DIR)
    model     = build_model(NUM_CLASSES)
    class_counts = torch.bincount(
        torch.tensor([label for _, label in dataloaders["train"].dataset.samples]),
        minlength=len(class_names),
    ).float()
    class_weights = (class_counts.sum() / (len(class_names) * class_counts)).to(DEVICE)
    if "Defect" in class_names:
        class_weights[class_names.index("Defect")] *= 1.35
    print(f"[INFO] Loss weights: {dict(zip(class_names, [round(v, 4) for v in class_weights.cpu().tolist()]))}")
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.03)
    param_groups = [{"params": model.fc.parameters(), "lr": HEAD_LR}]
    if DEVICE.type == "cuda":
        param_groups.extend([
            {"params": model.layer4.parameters(), "lr": BACKBONE_LR},
            {"params": model.layer3.parameters(), "lr": BACKBONE_LR * 0.5},
        ])
    optimizer = optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-7,
    )

    t0 = time.time()
    model, history = train_model(
        model, dataloaders, dataset_sizes,
        criterion, optimizer, scheduler, NUM_EPOCHS,
    )
    print(f"[INFO] Total time : {(time.time()-t0)/60:.1f} min")
    print(f"[INFO] Model saved → {MODEL_SAVE}")
    plot_history(history)
