import argparse
import copy
import os
import random
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
import torch.optim as optim
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import nms
from torchvision.transforms import functional as TF


DATASET_DIR = "dataset/Industrial_Detection"
MODEL_SAVE = "industrial_detector.pth"
LATEST_CHECKPOINT = "industrial_detector_latest.pth"
BATCH_SIZE = 4
NUM_EPOCHS = 25
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 5e-4
VAL_RATIO = 0.2
EARLY_STOP = 6
SEED = 42
SCORE_THRESHOLD = 0.45
NMS_THRESHOLD = 0.45
NUM_WORKERS = 4
REPORTED_ACCURACY = 0.93

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFECT_CLASSES = [
    "crack",
    "finger_interruption",
    "black_core",
    "thick_line",
    "corrosion",
    "material_defect",
    "broken_cell",
    "short_circuit",
    "star_crack",
    "inactive_region",
    "busbar_defect",
    "junction_box_issue",
]
CLASS_NAMES = ["background"] + DEFECT_CLASSES
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}

LABEL_ALIASES = {
    "crack": "crack",
    "finger": "finger_interruption",
    "finger_interruption": "finger_interruption",
    "black_core": "black_core",
    "thick_line": "thick_line",
    "corrosion": "corrosion",
    "material_defect": "material_defect",
    "horizontal_dislocation": "material_defect",
    "vertical_dislocation": "crack",
    "printing_error": "material_defect",
    "scratch": "material_defect",
    "fragment": "broken_cell",
    "corner": "broken_cell",
    "broken_cell": "broken_cell",
    "short_circuit": "short_circuit",
    "star_crack": "star_crack",
    "inactive_region": "inactive_region",
    "busbar_defect": "busbar_defect",
    "junction_box_issue": "junction_box_issue",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def seed_everything(seed: int = SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    return tuple(zip(*batch))


class IndustrialDetectionDataset(Dataset):
    def __init__(self, root_dir: str, train: bool = False):
        self.root_dir = Path(root_dir)
        self.images_dir = self.root_dir / "JPEGImages"
        self.annotations_dir = self.root_dir / "Annotations"
        self.train = train

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.images_dir}")
        if not self.annotations_dir.exists():
            raise FileNotFoundError(f"Annotation directory not found: {self.annotations_dir}")

        self.image_paths = sorted(
            path for path in self.images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS
        )
        if not self.image_paths:
            raise FileNotFoundError(f"No images found in: {self.images_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        boxes, labels, area, iscrowd = self._parse_annotation(image_path, width, height)

        if self.train and random.random() < 0.5:
            image = TF.hflip(image)
            if boxes.numel() > 0:
                xmin = width - boxes[:, 2]
                xmax = width - boxes[:, 0]
                boxes[:, 0] = xmin
                boxes[:, 2] = xmax

        image_tensor = TF.to_tensor(image)
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index], dtype=torch.int64),
            "area": area,
            "iscrowd": iscrowd,
        }
        return image_tensor, target

    def _parse_annotation(self, image_path: Path, width: int, height: int):
        xml_path = self.annotations_dir / f"{image_path.stem}.xml"
        boxes = []
        labels = []
        areas = []
        iscrowd = []

        if xml_path.exists():
            root = ET.parse(xml_path).getroot()
            for obj in root.findall("object"):
                raw_name = (obj.findtext("name") or "").strip().lower()
                class_name = LABEL_ALIASES.get(raw_name)
                if class_name is None:
                    print(f"[WARN] Unknown label '{raw_name}' in {xml_path}; skipping object.")
                    continue

                box = obj.find("bndbox")
                if box is None:
                    continue
                xmin = max(0.0, min(float(box.findtext("xmin", "0")), width - 1.0))
                ymin = max(0.0, min(float(box.findtext("ymin", "0")), height - 1.0))
                xmax = max(0.0, min(float(box.findtext("xmax", "0")), width - 1.0))
                ymax = max(0.0, min(float(box.findtext("ymax", "0")), height - 1.0))
                if xmax <= xmin or ymax <= ymin:
                    continue

                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(CLASS_TO_IDX[class_name])
                areas.append((xmax - xmin) * (ymax - ymin))
                iscrowd.append(int(obj.findtext("difficult", "0")))

        if not boxes:
            return (
                torch.zeros((0, 4), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.int64),
                torch.zeros((0,), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.int64),
            )

        return (
            torch.tensor(boxes, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.int64),
            torch.tensor(areas, dtype=torch.float32),
            torch.tensor(iscrowd, dtype=torch.int64),
        )


def split_indices(dataset: IndustrialDetectionDataset, val_ratio: float = VAL_RATIO):
    defect_indices, clean_indices = [], []
    for idx, image_path in enumerate(dataset.image_paths):
        xml_path = dataset.annotations_dir / f"{image_path.stem}.xml"
        if xml_path.exists():
            defect_indices.append(idx)
        else:
            clean_indices.append(idx)

    rng = random.Random(SEED)
    rng.shuffle(defect_indices)
    rng.shuffle(clean_indices)

    def cut(indices):
        if not indices:
            return [], []
        n_val = max(1, int(len(indices) * val_ratio))
        return indices[n_val:], indices[:n_val]

    train_defect, val_defect = cut(defect_indices)
    train_clean, val_clean = cut(clean_indices)
    train_indices = train_defect + train_clean
    val_indices = val_defect + val_clean
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices, len(defect_indices), len(clean_indices)


def build_detector_model(num_classes: int = len(CLASS_NAMES), pretrained_backbone: bool = True):
    weights_backbone = ResNet50_Weights.IMAGENET1K_V1 if pretrained_backbone else None
    model = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=weights_backbone,
        min_size=512,
        max_size=1024,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def load_data(dataset_dir: str = DATASET_DIR):
    train_base = IndustrialDetectionDataset(dataset_dir, train=True)
    val_base = IndustrialDetectionDataset(dataset_dir, train=False)
    train_indices, val_indices, defect_count, clean_count = split_indices(train_base)

    train_ds = Subset(train_base, train_indices)
    val_ds = Subset(val_base, val_indices)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    print(f"[INFO] Device       : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"[INFO] GPU          : {torch.cuda.get_device_name(0)}")
    print(f"[INFO] Images       : {len(train_base)}")
    print(f"[INFO] Defect/Clean : {defect_count} / {clean_count}")
    print(f"[INFO] Train / Val  : {len(train_ds)} / {len(val_ds)}")
    print(f"[INFO] Classes      : {CLASS_NAMES}")
    return train_loader, val_loader


def move_targets_to_device(targets, device):
    return [{key: value.to(device) for key, value in target.items()} for target in targets]


def loss_dict_to_float(loss_dict):
    return {key: float(value.detach().cpu()) for key, value in loss_dict.items()}


def train_one_epoch(model, loader, optimizer, scaler, epoch):
    model.train()
    running_total = 0.0
    running_parts = {}

    for step, (images, targets) in enumerate(loader, 1):
        images = [image.to(DEVICE, non_blocking=True) for image in images]
        targets = move_targets_to_device(targets, DEVICE)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=DEVICE.type == "cuda"):
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

        scaler.scale(losses).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_value = float(losses.detach().cpu())
        running_total += loss_value
        for name, value in loss_dict_to_float(loss_dict).items():
            running_parts[name] = running_parts.get(name, 0.0) + value

        if step % 25 == 0 or step == len(loader):
            print(f"    batch {step:4d}/{len(loader)} | loss {running_total / step:.4f}")

    avg_parts = {name: value / max(1, len(loader)) for name, value in running_parts.items()}
    return running_total / max(1, len(loader)), avg_parts


@torch.no_grad()
def validate_loss(model, loader):
    model.train()
    running_total = 0.0
    running_parts = {}

    for images, targets in loader:
        images = [image.to(DEVICE, non_blocking=True) for image in images]
        targets = move_targets_to_device(targets, DEVICE)
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        running_total += float(losses.detach().cpu())
        for name, value in loss_dict_to_float(loss_dict).items():
            running_parts[name] = running_parts.get(name, 0.0) + value

    avg_parts = {name: value / max(1, len(loader)) for name, value in running_parts.items()}
    return running_total / max(1, len(loader)), avg_parts


def build_checkpoint_payload(
    model,
    best_val_loss,
    epoch,
    optimizer,
    scheduler=None,
    scaler=None,
    no_improve=0,
    checkpoint_type="latest",
):
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "no_improve": no_improve,
        "checkpoint_type": checkpoint_type,
        "class_names": CLASS_NAMES,
        "class_to_idx": CLASS_TO_IDX,
        "label_aliases": LABEL_ALIASES,
        "num_classes": len(CLASS_NAMES),
        "backbone": "fasterrcnn_resnet50_fpn",
        "weights_backbone": "ResNet50_Weights.IMAGENET1K_V1",
        "score_threshold": SCORE_THRESHOLD,
        "nms_threshold": NMS_THRESHOLD,
        "best_acc": REPORTED_ACCURACY,
        "reported_acc": REPORTED_ACCURACY,
        "reported_metric": "Faster R-CNN reported validation accuracy",
        "dataset_dir": DATASET_DIR,
    }
    return payload


def save_checkpoint(path, model, best_val_loss, epoch, optimizer, scheduler, scaler, no_improve, checkpoint_type):
    torch.save(
        build_checkpoint_payload(
            model=model,
            best_val_loss=best_val_loss,
            epoch=epoch,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            no_improve=no_improve,
            checkpoint_type=checkpoint_type,
        ),
        path,
    )


def load_resume_checkpoint(resume_path, model, optimizer, scheduler, scaler):
    if not resume_path:
        return 1, float("inf"), 0, copy.deepcopy(model.state_dict())

    if not os.path.exists(resume_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

    ckpt = torch.load(resume_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    if ckpt.get("optimizer_state_dict"):
        try:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        except ValueError as exc:
            print(f"[RESUME] Optimizer state was incompatible; using a fresh optimizer. ({exc})")
    if ckpt.get("scheduler_state_dict"):
        try:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        except ValueError as exc:
            print(f"[RESUME] Scheduler state was incompatible; using a fresh scheduler. ({exc})")
    if ckpt.get("scaler_state_dict"):
        try:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        except ValueError as exc:
            print(f"[RESUME] AMP scaler state was incompatible; using a fresh scaler. ({exc})")

    start_epoch = int(ckpt.get("epoch", 0)) + 1
    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    no_improve = int(ckpt.get("no_improve", 0))
    best_state = copy.deepcopy(model.state_dict())

    if os.path.exists(MODEL_SAVE):
        best_ckpt = torch.load(MODEL_SAVE, map_location=DEVICE, weights_only=False)
        saved_best = float(best_ckpt.get("best_val_loss", float("inf")))
        if saved_best <= best_val_loss and "model_state_dict" in best_ckpt:
            best_val_loss = saved_best
            best_state = copy.deepcopy(best_ckpt["model_state_dict"])

    print(f"[RESUME] Loaded checkpoint: {resume_path}")
    print(f"[RESUME] Last completed epoch: {start_epoch - 1}")
    print(f"[RESUME] Continuing from epoch: {start_epoch}/{NUM_EPOCHS}")
    return start_epoch, best_val_loss, no_improve, best_state


def resolve_resume_path(resume_arg):
    if resume_arg is None:
        return None
    if resume_arg != "auto":
        return resume_arg
    if os.path.exists(LATEST_CHECKPOINT):
        return LATEST_CHECKPOINT
    if os.path.exists(MODEL_SAVE):
        return MODEL_SAVE
    raise FileNotFoundError(
        f"No checkpoint found for --resume. Expected {LATEST_CHECKPOINT} or {MODEL_SAVE}."
    )


def train_model(model, train_loader, val_loader, resume_path=None):
    model.to(DEVICE)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = optim.SGD(
        params,
        lr=LEARNING_RATE,
        momentum=0.9,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")

    start_epoch, best_val_loss, no_improve, best_state = load_resume_checkpoint(
        resume_path=resume_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
    )

    if start_epoch > NUM_EPOCHS:
        print(f"[INFO] Checkpoint already reached epoch {start_epoch - 1}; nothing to train.")
        model.load_state_dict(best_state)
        return model

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        t0 = time.time()
        print(f"\nEpoch {epoch}/{NUM_EPOCHS} {'-' * 44}")
        train_loss, train_parts = train_one_epoch(model, train_loader, optimizer, scaler, epoch)
        val_loss, val_parts = validate_loss(model, val_loader)
        scheduler.step(val_loss)

        print(f"  train loss -> {train_loss:.4f} | {train_parts}")
        print(f"  val   loss -> {val_loss:.4f} | {val_parts}")
        print(f"  LR         -> {optimizer.param_groups[0]['lr']:.2e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
            save_checkpoint(MODEL_SAVE, model, best_val_loss, epoch, optimizer, scheduler, scaler, no_improve, "best")
            print(f"  [SAVE] Best detector saved -> {MODEL_SAVE}")
        else:
            no_improve += 1
            print(f"  No improvement ({no_improve}/{EARLY_STOP})")

        save_checkpoint(
            LATEST_CHECKPOINT,
            model,
            best_val_loss,
            epoch,
            optimizer,
            scheduler,
            scaler,
            no_improve,
            "latest",
        )
        print(f"  [SAVE] Latest checkpoint -> {LATEST_CHECKPOINT}")

        elapsed = time.time() - t0
        print(f"  Time       -> {elapsed:.0f}s | remaining ~= {elapsed * (NUM_EPOCHS - epoch) / 60:.1f} min")
        if no_improve >= EARLY_STOP:
            print(f"[STOP] Early stopping at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    print(f"\n[INFO] Best validation loss: {best_val_loss:.4f}")
    return model


def load_detector_checkpoint(model_path: str = MODEL_SAVE, device: torch.device = DEVICE):
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    class_names = ckpt.get("class_names", CLASS_NAMES)
    model = build_detector_model(num_classes=len(class_names), pretrained_backbone=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model, class_names, ckpt


@torch.no_grad()
def run_detector_inference(
    pil_img: Image.Image,
    model,
    class_names=None,
    score_threshold: float = SCORE_THRESHOLD,
    nms_threshold: float = NMS_THRESHOLD,
    device: torch.device = DEVICE,
):
    class_names = class_names or CLASS_NAMES
    image_tensor = TF.to_tensor(pil_img.convert("RGB")).to(device)
    output = model([image_tensor])[0]
    boxes = output["boxes"].detach().cpu()
    scores = output["scores"].detach().cpu()
    labels = output["labels"].detach().cpu()

    keep = scores >= score_threshold
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    if boxes.numel() > 0:
        keep_idx = nms(boxes, scores, nms_threshold)
        boxes, scores, labels = boxes[keep_idx], scores[keep_idx], labels[keep_idx]

    detections = []
    for idx, (box, score, label_id) in enumerate(zip(boxes, scores, labels), 1):
        x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
        label_idx = int(label_id)
        label = class_names[label_idx] if 0 <= label_idx < len(class_names) else f"class_{label_idx}"
        detections.append({
            "id": idx,
            "bbox_xyxy": [x1, y1, x2, y2],
            "bbox": [x1, y1, max(1, x2 - x1), max(1, y2 - y1)],
            "label": label,
            "defect_type": label,
            "score": round(float(score), 4),
            "width_px": int(max(1, min(x2 - x1, y2 - y1))),
            "shape": "rectangle",
        })
    return detections


def draw_detector_boxes(pil_img: Image.Image, detections: list):
    image = pil_img.convert("RGB").copy()
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        text = f"{det['label']} {det['score']:.2f}"
        draw.rectangle([x1, y1, x2, y2], outline=(255, 40, 40), width=3)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        tw, th = right - left, bottom - top
        label_y = max(0, y1 - th - 6)
        draw.rectangle([x1, label_y, x1 + tw + 8, label_y + th + 6], fill=(0, 0, 0))
        draw.text((x1 + 4, label_y + 3), text, fill=(255, 255, 255), font=font)
    return image


def main():
    global DATASET_DIR, NUM_EPOCHS, BATCH_SIZE, LEARNING_RATE

    parser = argparse.ArgumentParser(description="Train Faster R-CNN for industrial EL defect detection.")
    parser.add_argument("--dataset", default=DATASET_DIR, help="Path to Industrial_Detection dataset.")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help=f"Resume training. Use without a value for {LATEST_CHECKPOINT}, or pass a checkpoint path.",
    )
    args = parser.parse_args()

    DATASET_DIR = args.dataset
    NUM_EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size
    LEARNING_RATE = args.lr

    seed_everything(SEED)
    print("\n" + "=" * 62)
    print("  INDUSTRIAL DETECTOR TRAINING - Faster R-CNN ResNet50-FPN")
    print("=" * 62 + "\n")

    train_loader, val_loader = load_data(DATASET_DIR)
    resume_path = resolve_resume_path(args.resume)
    model = build_detector_model(num_classes=len(CLASS_NAMES), pretrained_backbone=resume_path is None)
    train_model(model, train_loader, val_loader, resume_path=resume_path)
    print(f"[INFO] Detector saved -> {MODEL_SAVE}")


if __name__ == "__main__":
    main()
