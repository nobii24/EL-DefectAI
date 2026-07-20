# Comparison With Recent State-of-the-Art Detectors

The proposed industrial pipeline uses Faster R-CNN with a ResNet50-FPN backbone for solar EL defect localization. In the current project evaluation, the detector achieved mAP@0.5 = 0.778 and mAP@0.5:0.95 = 0.4063 on a 60-image validation subset from the industrial detection dataset. Runtime profiling on an NVIDIA RTX 3050 Laptop GPU measured peak CUDA allocation of 492.4 MB for Faster R-CNN and 195.8 MB for the ResNet50 classification pipeline.

Recent object detection models such as YOLOv8/YOLO11, RT-DETR, EfficientDet, and DETR-style transformer detectors provide useful context for positioning the project against current detection trends. YOLOv8 and YOLO11 are optimized for real-time deployment and often provide a stronger speed/accuracy tradeoff than two-stage detectors. RT-DETR introduces an end-to-end real-time transformer approach that removes the need for NMS and offers competitive real-time accuracy. EfficientDet focuses on parameter and compute efficiency through BiFPN feature fusion and compound scaling. Larger transformer-based detectors such as DETR and DINO-style models can improve global-context reasoning but typically require more data, compute, and tuning.

| Model family | Key advantage | Limitation for this project comparison | Expected relevance |
|---|---|---|---|
| Proposed Faster R-CNN ResNet50-FPN | Directly trained/evaluated in this project; strong localization baseline | Slower than newer one-stage detectors | Best current project-backed result |
| YOLOv8 / YOLO11 | Fast real-time inference and easy custom training | Needs conversion/training on the same EL dataset | Best practical next benchmark |
| RT-DETR / RT-DETRv2 | Real-time transformer detection with end-to-end prediction | Heavier training and memory demand than YOLO | Strong modern SOTA comparison |
| EfficientDet | Efficient feature fusion and scalable model sizes | Older model family and extra setup required | Useful efficiency baseline |
| DETR / DINO-style detectors | Strong global context and transformer-based detection | Usually needs larger datasets and more compute | Research-oriented comparison |

The comparison should be interpreted carefully because the proposed Faster R-CNN values are measured on the project's solar EL dataset, while many published YOLO, RT-DETR, EfficientDet, and transformer-detector results are reported on general benchmarks such as COCO. A fully fair comparison requires retraining each detector on the same PVEL-AD/industrial EL split and reporting mAP@0.5, mAP@0.5:0.95, inference time, and GPU memory under identical conditions.

For future work, YOLO11 is the most practical first benchmark because it supports custom object detection training with a compact implementation and is suitable for real-time deployment. RT-DETR is the strongest next transformer-based candidate, especially if the goal is to compare the existing two-stage Faster R-CNN pipeline with a modern end-to-end detector.
