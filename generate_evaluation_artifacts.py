import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate_pipeline_accuracy import build_eval_dataset
from generate_detector_pr_curve import (
    MIN_SCORE,
    build_validation_loader,
    collect_detections,
    compute_pr,
)
from model_utils import load_checkpoint
from train_industrial_detector import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATASET_DIR,
    DEVICE,
    MODEL_SAVE,
    collate_fn,
    load_detector_checkpoint,
)


OUT_DIR = Path("Model Images")
RESNET_CM_PATH = OUT_DIR / "resnet50_confusion_matrix.png"
FRCNN_MAP_PATH = OUT_DIR / "faster_rcnn_map_50_95.png"
GPU_MEMORY_PATH = OUT_DIR / "gpu_memory_usage_both_models.png"
SUMMARY_PATH = OUT_DIR / "evaluation_artifacts_summary.json"


def evaluate_resnet_confusion(model_path, dataset_dir, batch_size):
    model, class_names, backbone = load_checkpoint(model_path, DEVICE)
    dataset = build_eval_dataset(dataset_dir, class_names, stress="none")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=DEVICE.type == "cuda",
    )

    confusion = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    correct = 0
    total = 0

    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            preds = model(images).argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += int(labels.numel())
            for label, pred in zip(labels.cpu().tolist(), preds.cpu().tolist()):
                confusion[label, pred] += 1

    accuracy = correct / max(total, 1)
    plot_confusion_matrix(confusion, class_names, RESNET_CM_PATH, accuracy, total)
    return {
        "model": str(model_path),
        "backbone": backbone,
        "dataset": str(dataset_dir),
        "samples": total,
        "accuracy": accuracy,
        "class_names": class_names,
        "confusion_matrix": confusion.tolist(),
        "output": str(RESNET_CM_PATH),
    }


def plot_confusion_matrix(confusion, class_names, output_path, accuracy, total):
    row_sums = confusion.sum(axis=1, keepdims=True)
    normalized = np.divide(
        confusion,
        np.maximum(row_sums, 1),
        out=np.zeros_like(confusion, dtype=float),
        where=row_sums != 0,
    )

    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=180)
    image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_title(f"Confusion Matrix - ResNet50\nAccuracy={accuracy * 100:.2f}% | Samples={total}")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(class_names)), labels=class_names, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(class_names)), labels=class_names)

    for i in range(confusion.shape[0]):
        for j in range(confusion.shape[1]):
            value = confusion[i, j]
            pct = normalized[i, j] * 100
            text_color = "white" if normalized[i, j] > 0.55 else "#111827"
            ax.text(j, i, f"{value}\n{pct:.1f}%", ha="center", va="center", color=text_color, fontsize=8)

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized rate")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def clone_ground_truths(ground_truths):
    cloned = {}
    for class_id, entries in ground_truths.items():
        cloned[class_id] = {}
        for image_key, entry in entries.items():
            cloned[class_id][image_key] = {
                "boxes": entry["boxes"].clone(),
                "matched": np.zeros(len(entry["boxes"]), dtype=bool),
            }
    return cloned


def evaluate_detector_map(model_path, dataset_dir, batch_size, max_images):
    model, checkpoint_class_names, _ = load_detector_checkpoint(model_path, DEVICE)
    if checkpoint_class_names != CLASS_NAMES:
        print(f"[WARN] Checkpoint class names differ from script constants: {checkpoint_class_names}")

    loader, image_count = build_validation_loader(
        dataset_dir,
        max_images=max_images,
        batch_size=batch_size,
    )
    ground_truths, detections = collect_detections(model, loader)

    iou_thresholds = [round(value, 2) for value in np.arange(0.50, 0.96, 0.05)]
    ap_by_iou = {}
    per_class_ap = {class_name: [] for class_name in CLASS_NAMES[1:]}

    import generate_detector_pr_curve as pr_module

    previous_iou = pr_module.IOU_THRESHOLD
    try:
        for iou in iou_thresholds:
            pr_module.IOU_THRESHOLD = iou
            aps = []
            for class_id, class_name in enumerate(CLASS_NAMES[1:], 1):
                result = compute_pr(clone_ground_truths(ground_truths), detections, class_id)
                if result is None:
                    continue
                _, _, ap, _ = result
                aps.append(ap)
                per_class_ap[class_name].append(ap)
            ap_by_iou[f"{iou:.2f}"] = float(np.mean(aps)) if aps else 0.0
    finally:
        pr_module.IOU_THRESHOLD = previous_iou

    map_50_95 = float(np.mean(list(ap_by_iou.values()))) if ap_by_iou else 0.0
    plot_map(ap_by_iou, map_50_95, image_count, FRCNN_MAP_PATH)
    return {
        "model": str(model_path),
        "dataset": str(dataset_dir),
        "images": image_count,
        "min_score": MIN_SCORE,
        "iou_thresholds": iou_thresholds,
        "mAP@0.5:0.95": map_50_95,
        "mAP_by_iou": ap_by_iou,
        "per_class_AP_mean_0.5_0.95": {
            name: float(np.mean(values)) if values else None
            for name, values in per_class_ap.items()
        },
        "output": str(FRCNN_MAP_PATH),
    }


def plot_map(ap_by_iou, map_50_95, image_count, output_path):
    labels = list(ap_by_iou.keys())
    values = [ap_by_iou[label] for label in labels]

    fig, ax = plt.subplots(figsize=(8.4, 5.4), dpi=180)
    bars = ax.bar(labels, values, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.7)
    ax.axhline(map_50_95, color="#dc2626", linestyle="--", linewidth=1.2, label=f"mAP@0.5:0.95={map_50_95:.3f}")
    ax.set_title(f"Faster R-CNN Detection mAP Across IoU Thresholds\nValidation images={image_count}")
    ax.set_xlabel("IoU Threshold")
    ax.set_ylabel("Mean Average Precision")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right")

    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.2f}", ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def measure_peak_cuda(label, build_and_run):
    if DEVICE.type != "cuda":
        return {
            "model": label,
            "device": str(DEVICE),
            "cuda_available": False,
            "peak_allocated_mb": None,
            "peak_reserved_mb": None,
            "note": "CUDA is not available, so GPU memory could not be measured.",
        }

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    build_and_run()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak_allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
    torch.cuda.empty_cache()
    return {
        "model": label,
        "device": torch.cuda.get_device_name(0),
        "cuda_available": True,
        "peak_allocated_mb": peak_allocated,
        "peak_reserved_mb": peak_reserved,
        "elapsed_seconds": elapsed,
    }


def evaluate_gpu_memory(resnet_model_path, resnet_dataset_dir, detector_model_path, detector_dataset_dir):
    if DEVICE.type != "cuda":
        memory = [
            estimate_inference_memory("ResNet50", resnet_model_path, resnet_dataset_dir, "resnet"),
            estimate_inference_memory("Faster R-CNN", detector_model_path, detector_dataset_dir, "detector"),
        ]
        plot_gpu_memory(memory, GPU_MEMORY_PATH)
        return {
            "measurements": memory,
            "output": str(GPU_MEMORY_PATH),
            "note": "CUDA is not available, so the chart shows estimated model/input memory instead of measured peak CUDA memory.",
        }

    def run_resnet():
        model, class_names, _ = load_checkpoint(resnet_model_path, DEVICE)
        dataset = build_eval_dataset(resnet_dataset_dir, class_names, stress="none")
        image, _ = dataset[0]
        with torch.no_grad():
            _ = model(image.unsqueeze(0).to(DEVICE))
        del model

    def run_detector():
        model, _, _ = load_detector_checkpoint(detector_model_path, DEVICE)
        dataset = __import__("train_industrial_detector").IndustrialDetectionDataset(detector_dataset_dir, train=False)
        image, _ = dataset[0]
        with torch.no_grad():
            _ = model([image.to(DEVICE)])
        del model

    memory = [
        measure_peak_cuda("ResNet50", run_resnet),
        measure_peak_cuda("Faster R-CNN", run_detector),
    ]
    plot_gpu_memory(memory, GPU_MEMORY_PATH)
    return {"measurements": memory, "output": str(GPU_MEMORY_PATH)}


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def module_memory_mb(model):
    total = 0
    for param in model.parameters():
        total += tensor_bytes(param)
    for buffer in model.buffers():
        total += tensor_bytes(buffer)
    return total / (1024 ** 2)


def estimate_inference_memory(label, model_path, dataset_dir, model_kind):
    if model_kind == "resnet":
        model, class_names, _ = load_checkpoint(model_path, torch.device("cpu"))
        dataset = build_eval_dataset(dataset_dir, class_names, stress="none")
        image, _ = dataset[0]
        input_mb = tensor_bytes(image.unsqueeze(0)) / (1024 ** 2)
    else:
        model, _, _ = load_detector_checkpoint(model_path, torch.device("cpu"))
        dataset_module = __import__("train_industrial_detector")
        dataset = dataset_module.IndustrialDetectionDataset(dataset_dir, train=False)
        image, _ = dataset[0]
        input_mb = tensor_bytes(image) / (1024 ** 2)

    model_mb = module_memory_mb(model)
    estimated_total_mb = model_mb + input_mb
    del model
    return {
        "model": label,
        "device": "cpu",
        "cuda_available": False,
        "estimated_model_mb": model_mb,
        "estimated_input_mb": input_mb,
        "estimated_total_mb": estimated_total_mb,
        "peak_allocated_mb": None,
        "peak_reserved_mb": None,
        "note": "CUDA is not available; this is an estimate from model parameters, buffers, and one input tensor.",
    }


def plot_gpu_memory(memory, output_path):
    labels = [item["model"] for item in memory]
    measured = all(item.get("cuda_available") for item in memory)
    if measured:
        allocated = [item["peak_allocated_mb"] or 0.0 for item in memory]
        reserved = [item["peak_reserved_mb"] or 0.0 for item in memory]
    else:
        allocated = [item.get("estimated_model_mb") or 0.0 for item in memory]
        reserved = [item.get("estimated_total_mb") or 0.0 for item in memory]

    fig, ax = plt.subplots(figsize=(7.8, 5.0), dpi=180)
    x = np.arange(len(labels))
    width = 0.34
    first_label = "Peak allocated" if measured else "Estimated model"
    second_label = "Peak reserved" if measured else "Estimated model + input"
    ax.bar(x - width / 2, allocated, width, label=first_label, color="#16a34a")
    ax.bar(x + width / 2, reserved, width, label=second_label, color="#f97316")
    title = "GPU Memory Usage During Single-Image Inference"
    if not measured:
        title += "\nCUDA unavailable: showing estimated memory"
    ax.set_title(title)
    ax.set_ylabel("Memory (MB)")
    ax.set_xticks(x, labels)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    for xpos, value in zip(x - width / 2, allocated):
        ax.text(xpos, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    for xpos, value in zip(x + width / 2, reserved):
        ax.text(xpos, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate report artifacts for ResNet50 and Faster R-CNN evaluation.")
    parser.add_argument("--resnet-model", default="model.pth")
    parser.add_argument("--resnet-dataset", default="dataset")
    parser.add_argument("--detector-model", default=MODEL_SAVE)
    parser.add_argument("--detector-dataset", default=DATASET_DIR)
    parser.add_argument("--resnet-batch-size", type=int, default=32)
    parser.add_argument("--detector-batch-size", type=int, default=1)
    parser.add_argument(
        "--detector-max-images",
        type=int,
        default=60,
        help="Validation images for mAP. Use 0 for the full validation split.",
    )
    args = parser.parse_args()

    detector_max_images = None if args.detector_max_images == 0 else args.detector_max_images
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = {
        "device": str(DEVICE),
        "resnet50_confusion_matrix": evaluate_resnet_confusion(
            args.resnet_model,
            args.resnet_dataset,
            args.resnet_batch_size,
        ),
        "faster_rcnn_map": evaluate_detector_map(
            args.detector_model,
            args.detector_dataset,
            args.detector_batch_size,
            detector_max_images,
        ),
        "gpu_memory_usage": evaluate_gpu_memory(
            args.resnet_model,
            args.resnet_dataset,
            args.detector_model,
            args.detector_dataset,
        ),
    }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n[SAVED] Evaluation artifacts")
    print(f"  1. {RESNET_CM_PATH}")
    print(f"  2. {FRCNN_MAP_PATH}")
    print(f"  3. {GPU_MEMORY_PATH}")
    print(f"  4. {SUMMARY_PATH}")
    print(f"[RESULT] ResNet50 accuracy: {summary['resnet50_confusion_matrix']['accuracy'] * 100:.2f}%")
    print(f"[RESULT] Faster R-CNN mAP@0.5:0.95: {summary['faster_rcnn_map']['mAP@0.5:0.95']:.4f}")
    for item in summary["gpu_memory_usage"]["measurements"]:
        if item["cuda_available"]:
            print(
                f"[RESULT] {item['model']} peak GPU memory: "
                f"{item['peak_allocated_mb']:.1f} MB allocated, {item['peak_reserved_mb']:.1f} MB reserved"
            )
        else:
            estimated = item.get("estimated_total_mb")
            if estimated is None:
                print(f"[RESULT] {item['model']} GPU memory: CUDA not available")
            else:
                print(
                    f"[RESULT] {item['model']} estimated GPU memory: "
                    f"{estimated:.1f} MB (CUDA not available for measured peak)"
                )


if __name__ == "__main__":
    main()
