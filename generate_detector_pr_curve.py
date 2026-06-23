import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.ops import box_iou

from train_industrial_detector import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATASET_DIR,
    MODEL_SAVE,
    SEED,
    DEVICE,
    IndustrialDetectionDataset,
    collate_fn,
    load_detector_checkpoint,
    split_indices,
)


IOU_THRESHOLD = 0.50
MIN_SCORE = 0.001
DEFAULT_OUTPUT_PATH = Path("Model Images/industrial_faster_rcnn_pr_curve.png")


def voc_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    changed = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changed + 1] - mrec[changed]) * mpre[changed + 1]))


def build_validation_loader(dataset_dir, max_images=None, batch_size=BATCH_SIZE):
    base_dataset = IndustrialDetectionDataset(dataset_dir, train=False)
    _, val_indices, defect_count, clean_count = split_indices(base_dataset)
    if max_images is not None:
        val_indices = val_indices[:max_images]
    val_dataset = Subset(base_dataset, val_indices)
    loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
        collate_fn=collate_fn,
    )
    print(f"[INFO] Dataset images: {len(base_dataset)}")
    print(f"[INFO] Defect/Clean : {defect_count} / {clean_count}")
    print(f"[INFO] Validation   : {len(val_dataset)}")
    print(f"[INFO] Seed         : {SEED}")
    return loader, len(val_dataset)


def collect_detections(model, loader):
    ground_truths = {class_id: {} for class_id in range(1, len(CLASS_NAMES))}
    detections = {class_id: [] for class_id in range(1, len(CLASS_NAMES))}
    image_key = 0

    model.eval()
    with torch.no_grad():
        for step, (images, targets) in enumerate(loader, 1):
            images = [image.to(DEVICE, non_blocking=True) for image in images]
            outputs = model(images)

            for output, target in zip(outputs, targets):
                current_key = image_key
                image_key += 1

                gt_boxes = target["boxes"].cpu()
                gt_labels = target["labels"].cpu()
                for class_id in range(1, len(CLASS_NAMES)):
                    class_boxes = gt_boxes[gt_labels == class_id]
                    ground_truths[class_id][current_key] = {
                        "boxes": class_boxes,
                        "matched": np.zeros(len(class_boxes), dtype=bool),
                    }

                boxes = output["boxes"].detach().cpu()
                scores = output["scores"].detach().cpu()
                labels = output["labels"].detach().cpu()
                keep = scores >= MIN_SCORE
                for box, score, label in zip(boxes[keep], scores[keep], labels[keep]):
                    class_id = int(label)
                    if class_id <= 0 or class_id >= len(CLASS_NAMES):
                        continue
                    detections[class_id].append(
                        {
                            "image_key": current_key,
                            "box": box.unsqueeze(0),
                            "score": float(score),
                        }
                    )

            if step % 1 == 0 or step == len(loader):
                print(f"[INFO] Evaluated batch {step}/{len(loader)}")

    return ground_truths, detections


def compute_pr(ground_truths, detections, class_id):
    class_gt = ground_truths[class_id]
    class_detections = sorted(detections[class_id], key=lambda item: item["score"], reverse=True)
    total_gt = sum(len(item["boxes"]) for item in class_gt.values())

    if total_gt == 0:
        return None

    tp = np.zeros(len(class_detections), dtype=np.float32)
    fp = np.zeros(len(class_detections), dtype=np.float32)

    for idx, detection in enumerate(class_detections):
        gt_entry = class_gt[detection["image_key"]]
        gt_boxes = gt_entry["boxes"]

        if len(gt_boxes) == 0:
            fp[idx] = 1.0
            continue

        ious = box_iou(detection["box"], gt_boxes).squeeze(0)
        best_iou, best_gt_idx = torch.max(ious, dim=0)
        best_gt_idx = int(best_gt_idx)

        if float(best_iou) >= IOU_THRESHOLD and not gt_entry["matched"][best_gt_idx]:
            tp[idx] = 1.0
            gt_entry["matched"][best_gt_idx] = True
        else:
            fp[idx] = 1.0

    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)
    recall = cumulative_tp / max(total_gt, 1)
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)
    ap = voc_ap(recall, precision)
    return recall, precision, ap, total_gt


def plot_curve(metrics, output_path, image_count):
    plt.figure(figsize=(8.2, 6.2), dpi=180)
    colors = plt.cm.tab20(np.linspace(0, 1, max(1, len(metrics))))
    aps = []

    for color, (class_name, recall, precision, ap, total_gt) in zip(colors, metrics):
        aps.append(ap)
        plt.plot(
            recall,
            precision,
            linewidth=1.4,
            color=color,
            label=f"{class_name} AP={ap:.3f} ({total_gt})",
        )

    mean_ap = float(np.mean(aps)) if aps else 0.0
    plt.title("Precision-Recall Curve - Industrial Faster R-CNN", fontsize=11)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.02)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    plt.legend(loc="lower left", fontsize=6.5, frameon=True)
    plt.text(
        0.99,
        0.02,
        f"IoU={IOU_THRESHOLD:.2f} | Images={image_count} | mAP@0.5={mean_ap:.3f}",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#4b5563",
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    return mean_ap


def main():
    parser = argparse.ArgumentParser(description="Generate PR curve for the industrial Faster R-CNN detector.")
    parser.add_argument("--model", default=MODEL_SAVE)
    parser.add_argument("--dataset", default=DATASET_DIR)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Limit validation images for quick CPU runs. Omit for the full validation split.",
    )
    args = parser.parse_args()

    model, class_names, _ = load_detector_checkpoint(args.model, DEVICE)
    if class_names != CLASS_NAMES:
        print(f"[WARN] Checkpoint class names differ from script constants: {class_names}")

    loader, image_count = build_validation_loader(args.dataset, max_images=args.max_images, batch_size=args.batch_size)
    ground_truths, detections = collect_detections(model, loader)

    metrics = []
    for class_id, class_name in enumerate(CLASS_NAMES[1:], 1):
        result = compute_pr(ground_truths, detections, class_id)
        if result is None:
            print(f"[SKIP] {class_name}: no ground-truth boxes in validation split")
            continue
        recall, precision, ap, total_gt = result
        metrics.append((class_name, recall, precision, ap, total_gt))
        print(f"[INFO] {class_name}: AP@0.5={ap:.4f} | GT boxes={total_gt}")

    output_path = Path(args.output)
    mean_ap = plot_curve(metrics, output_path, image_count)
    print(f"[SAVED] {output_path}")
    print(f"[INFO] Industrial Faster R-CNN: mAP@0.5={mean_ap:.4f}")


if __name__ == "__main__":
    main()
