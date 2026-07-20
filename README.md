<div align="center">

# EL-DefectAI

**Dual-pipeline solar inspection system using ResNet50, Faster R-CNN, Grad-CAM, Flask, and real functional testing**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?style=for-the-badge&logo=flask&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-Functional%20Testing-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

</div>

EL-DefectAI is a web-based electroluminescence (EL) inspection system for solar photovoltaic panels. It combines deep learning, explainable AI, and a monitoring dashboard so that solar cell defects are not only detected, but also converted into practical maintenance information such as severity, action, crack size, defect type, and estimated power loss.

---

## Highlights

| Area | Capability |
|---|---|
| Local structured inspection | ResNet50-based solar cell crack classification |
| Industrial inspection | Faster R-CNN-based full-panel defect localization |
| Explainability | Grad-CAM heatmaps for visual model reasoning |
| Maintenance intelligence | Severity, action, crack size, defect type, and power-loss estimation |
| Monitoring | Flask dashboard, history, analytics, batch processing, automation, PDF/Excel export |
| Validation | Real functional pytest suite with module-wise HTML outputs |

## Project Preview

| Dashboard and Monitoring | Dual Pipeline Methodology |
|---|---|
| ![Dashboard](project%20images/fig_dashboard.png) | ![Methodology](project%20images/fig_methodology.png) |

| Structured Grad-CAM Output | Industrial Faster R-CNN Detection |
|---|---|
| ![Grad-CAM structured result](project%20images/fig_gradcam_structured.png) | ![Faster R-CNN detection](project%20images/fig_frcnn_detection.png) |

## What This Project Does

Solar panel microcracks and industrial defects are often hidden inside the cell structure and are difficult to identify visually. EL imaging makes these defects visible, but manually checking a large number of EL images is slow and inconsistent.

This project solves that problem using two separate AI pipelines:

1. **Local structured pipeline**
   - Uses **ResNet50** for cell-level defect classification.
   - Works with structured EL cell images and grid-based panel images.
   - Produces defect/non-defect prediction, confidence, severity, crack size, and Grad-CAM heatmap.

2. **Industrial raw EL pipeline**
   - Uses an industrial binary classifier with **Faster R-CNN** defect localization.
   - Works with full industrial EL panel images.
   - Detects defect regions, draws bounding boxes, labels industrial defect type, estimates micro/macro size, and calculates power loss.

The system is wrapped in a Flask web application with authentication, dashboards, history tracking, batch analysis, automation support, PDF/Excel export, and functional pytest validation.

## Key Features

- ResNet50-based structured solar cell crack detection.
- Faster R-CNN-based industrial defect localization.
- Grad-CAM heatmap explainability.
- Defect severity grading: Low, Medium, High, None, or Uncertain.
- Maintenance recommendation such as Monitor, Inspect, Replace, or Clear.
- Crack type and crack size estimation.
- Power loss estimation for local and industrial pipelines.
- Flask dashboard with analytics, history, profile, PDF/Excel export, and batch processing.
- Secure login and role-based access.
- Automation API support with API keys.
- Functional pytest framework with HTML and coverage outputs.

## Performance Summary

| Component | Model / Method | Result |
|---|---|---|
| Structured crack classification | ResNet50 | 83.28% accuracy across 5 crack types |
| Industrial defect localization | Faster R-CNN ResNet50-FPN | 93.0% defect detection rate; mAP@0.5 = 0.778; mAP@0.5:0.95 = 0.4063 |
| GPU memory usage | RTX 3050 Laptop GPU | ResNet50: 195.8 MB peak allocated; Faster R-CNN: 492.4 MB peak allocated |
| Explainability | Grad-CAM | Heatmap visualization for defect-sensitive regions |
| Monitoring | Flask dashboard + SQLite storage | Prediction history, monitoring charts, exported files, and inspection logs |
| Maintenance intelligence | Severity, action, crack-size, and power-loss logic | Decision-ready recommendations for inspection and replacement |

## Comparison With Recent Object Detectors

The industrial detector in this project was evaluated directly on the solar EL defect dataset using the saved Faster R-CNN checkpoint. Newer detectors such as YOLOv8/YOLO11, RT-DETR, EfficientDet, and DETR-style transformer models are included below as state-of-the-art reference families. Their published benchmark numbers are usually reported on COCO or other general object detection datasets, so they are useful for positioning the project but are not a same-dataset replacement for retraining them on the PVEL-AD/solar EL data.

| Detector / Family | Main Strength | Typical Role in Current SOTA | Comparison to This Project |
|---|---|---|---|
| Faster R-CNN ResNet50-FPN, proposed industrial pipeline | Strong two-stage localization, stable on small/medium datasets | Reliable classical deep detector baseline | Measured on this project: mAP@0.5 = 0.778, mAP@0.5:0.95 = 0.4063, peak GPU allocation = 492.4 MB |
| YOLOv8 / YOLO11 | Real-time one-stage detection with strong speed/accuracy tradeoff | Modern deployment-friendly detector family | Likely faster for field deployment, but must be trained on the same solar EL annotations for fair accuracy comparison |
| RT-DETR / RT-DETRv2 | Real-time transformer detector with end-to-end prediction and no NMS dependency | Strong recent real-time transformer alternative to YOLO-style detectors | Promising for accuracy and speed, but heavier training and benchmarking are needed on the project dataset |
| EfficientDet | Efficient BiFPN-based scaling across small to large models | Efficient detector family for constrained hardware | Useful comparison for model efficiency, but older than YOLO11/RT-DETR and requires a separate training pipeline |
| DETR / DINO-style transformer detectors | Global context modeling and end-to-end object detection | High-accuracy transformer-based detection research line | May improve complex multi-defect reasoning, but often needs more data, compute, and tuning than Faster R-CNN |

For a strict experimental comparison, each detector should be trained and evaluated on the same `dataset/Industrial_Detection` split using the same metrics: mAP@0.5, mAP@0.5:0.95, inference time, and GPU memory. On the current RTX 3050 Laptop GPU, YOLO fine-tuning is the most practical next benchmark; RT-DETR and larger transformer detectors are more compute-intensive.


## Project Workflow

This workflow matches the implemented application flow from pipeline selection to dashboard monitoring.

```text
1. Pipeline Selection
        ↓
2. Image Upload
        ↓
3. Image Preprocessing
        ↓
4A. ResNet50 Structured Detection
        ↓
4B. Faster R-CNN Industrial Detection
        ↓
5. Grad-CAM Explainability
        ↓
6. Results & Visualizations
        ↓
7. PDF / Excel Export
        ↓
8. Dashboard Monitoring
```

In simple terms, the user chooses the right inspection mode, uploads an EL image, the system preprocesses it, runs the suitable AI pipeline, explains the decision visually, saves the result, and makes it available through dashboards and downloadable outputs.

## Technologies Used

### Backend

- Python
- Flask
- SQLite
- Secure API automation endpoints

### Deep Learning

- PyTorch
- Torchvision
- OpenCV
- NumPy
- Matplotlib

### Models

- ResNet50
- Faster R-CNN
- Grad-CAM

### Frontend

- HTML
- CSS
- JavaScript

### Export and Automation

- PDF generation
- OpenPyXL
- Schedule

### Testing

- Pytest
- Pytest-HTML
- Pytest-Cov

## System Architecture

The system follows a three-tier architecture. Users interact through the web interface, the application layer performs preprocessing and AI inference, and the data layer stores inspection history, monitoring records, generated files, and API communication data.

```mermaid
flowchart TB
    U[Users / Admin<br/>Maintenance Engineers,<br/>Industrial Teams, Academic Users]

    subgraph T1[Tier 1: Presentation Layer - Web UI]
        L[User Login<br/>Authentication & Access]
        D[Dashboard<br/>System Overview & Monitoring]
        P[Pipeline Selection<br/>Choose Analysis Pipeline]
        UP[Upload EL Image<br/>Electroluminescence Input]
        M[Monitoring<br/>Real-time System Monitoring]
        RR[Results & Export<br/>View Results and Download Files]
    end

    subgraph T2[Tier 2: Processing Layer - Application & AI Services]
        PRE[Image Preprocessing<br/>Resize, Normalize, Enhance, Noise Reduction]
        ANA[Defect Detection & Analysis<br/>Pipeline-based Processing]
        RES[Structured Pipeline<br/>ResNet50 Classification<br/>Severity, Confidence, Power Loss]
        IND[Industrial Pipeline<br/>Faster R-CNN Detection<br/>Bounding Boxes, Area, Severity]
        XAI[Explainability Module<br/>Grad-CAM Visualization]
        VIS[Results Visualization<br/>Predictions and Insights]
        REP[PDF / Excel Export<br/>Generate Downloadable Files]
    end

    subgraph T3[Tier 3: Data Layer - Management & Storage]
        DB[Database Management<br/>User and System Data]
        HIST[Inspection History<br/>Prediction Logs]
        DASH[Dashboard Data<br/>Monitoring Charts]
        STORE[File Storage<br/>Generated Outputs]
        API[API Communication<br/>Automation / External Exchange]
    end

    subgraph EXT[External Services & Data]
        SQL[(SQLite Database<br/>Users, History, Outputs, Logs)]
        MODELS[Trained AI Models<br/>ResNet50, Faster R-CNN, Grad-CAM]
        LIBS[External Libraries<br/>PyTorch, OpenCV, Torchvision, NumPy]
        AUTO[API & Automation<br/>Secure APIs, Automation Engine]
    end

    U --> L
    L --> D
    D --> P
    P --> UP
    UP --> M
    M --> RR
    RR --> PRE
    PRE --> ANA
    ANA --> RES
    ANA --> IND
    RES --> XAI
    IND --> XAI
    XAI --> VIS
    VIS --> REP
    REP --> STORE
    VIS --> DASH
    STORE --> HIST
    HIST --> DB
    DB --> API
    DB <--> SQL
    RES <--> MODELS
    IND <--> MODELS
    XAI <--> MODELS
    PRE <--> LIBS
    API <--> AUTO
```

### Architecture Layers

| Layer | Main Modules | Responsibility |
|---|---|---|
| Tier 1: Presentation Layer | Login, dashboard, pipeline selection, image upload, monitoring, results and export | Provides the user-facing web interface for inspection workflows |
| Tier 2: Processing Layer | Preprocessing, ResNet50 structured pipeline, Faster R-CNN industrial pipeline, Grad-CAM, visualization, PDF/Excel export | Executes AI inference, explanation, analysis, and downloadable output preparation |
| Tier 3: Data Layer | SQLite database, inspection history, dashboard data, generated file storage, API communication | Stores system data, prediction logs, generated outputs, and monitoring records |
| External Services & Data | Trained models, PyTorch/OpenCV/Torchvision/NumPy, API automation | Supplies model execution, image processing, automation, and integration support |



## Visual Results

### Defect Categories

| Industrial Defect Types | Crack Morphologies |
|---|---|
| ![Industrial defect types](project%20images/fig_defect_types.png) | ![Crack types](project%20images/fig_crack_types.png) |

### Model Training and Evaluation

| ResNet50 Training Curves | Faster R-CNN PR Curves |
|---|---|
| ![ResNet50 training curves](Model%20Images/fig_resnet50_train_curves.png) | ![Faster R-CNN PR curve](Model%20Images/industrial_faster_rcnn_pr_curve_subset60.png) |

| ResNet50 PR Curve | Power Loss Comparison |
|---|---|
| ![ResNet50 PR curve](Model%20Images/local_resnet50_pr_curve.png) | ![Power loss comparison](Model%20Images/power_loss_pipeline_comparison.png) |

## Main Project Structure

```text
.
├── server.py                         # Flask backend and API routes
├── main.py                           # Main inference pipelines
├── analysis.py                       # Severity, recommendation, industrial features
├── gradcam.py                        # Grad-CAM standalone explanation script
├── model_utils.py                    # Model loading utilities
├── phase1_model.py                   # ResNet50 training logic
├── train_industrial_detector.py      # Faster R-CNN detector training/inference
├── train_industrial_model.py         # Industrial binary classifier training
├── panel_splitter.py                 # Structured panel/grid cell splitting
├── utils.py                          # History, quality, and helper utilities
├── templates/                        # Flask HTML pages
├── static/                           # CSS and JavaScript assets
├── dataset/                          # EL datasets and industrial data
├── Results/                          # Saved analysis outputs
├── Model Images/                     # Model plots and diagrams
├── project images/                   # README visuals
├── automated_tests/                  # Functional pytest test suite
├── test_reports/                     # HTML outputs from tests
├── model.pth                         # Local ResNet50 checkpoint
├── industrial_model.pth              # Industrial classifier checkpoint
├── industrial_detector.pth           # Faster R-CNN detector checkpoint
└── industrial_detector_latest.pth     # Latest detector checkpoint
```

## Models Used

| File | Purpose |
|---|---|
| `model.pth` | ResNet50 local structured defect classifier |
| `industrial_model.pth` | Industrial binary classifier |
| `industrial_detector.pth` | Faster R-CNN industrial defect detector |
| `industrial_detector_latest.pth` | Latest Faster R-CNN detector checkpoint |

The checkpoints are large and should be copied with the project folder when moving the system to another machine.

## Setup

### Linux / Ubuntu / macOS

```bash
bash setup.sh
./venv/bin/python server.py
```

### Windows

```bat
setup.bat
venv\Scripts\python server.py
```

After the server starts, open:

```text
http://127.0.0.1:5000
```

Default credentials used during project testing:

```text
Admin:    admin / admin123
Engineer: userX / user123
```

## Running the Application

Start the Flask application:

```bash
venv/bin/python server.py
```

Useful pages:

| Page | URL |
|---|---|
| Landing page | `http://127.0.0.1:5000/` |
| Pipeline selection | `http://127.0.0.1:5000/analyze` |
| Local structured analysis | `http://127.0.0.1:5000/local-analyze` |
| Industrial raw EL analysis | `http://127.0.0.1:5000/industrial-analyze` |
| Dashboard | `http://127.0.0.1:5000/overview` |
| History | `http://127.0.0.1:5000/history` |
| Batch processing | `http://127.0.0.1:5000/batch` |
| Automation | `http://127.0.0.1:5000/automation` |

## Command-Line Usage

Run smart analysis on a specific image:

```bash
venv/bin/python analysis.py --image dataset/Defect/cell0171.png
```

Run Grad-CAM on a specific image:

```bash
venv/bin/python gradcam.py --image dataset/Defect/cell0077.png
```

Pick a random test image:

```bash
venv/bin/python analysis.py --auto
venv/bin/python gradcam.py --auto
```

Evaluate pipeline accuracy:

```bash
venv/bin/python evaluate_pipeline_accuracy.py --pipeline local
venv/bin/python evaluate_pipeline_accuracy.py --pipeline industrial
```

## Automated Testing

The project includes a functional pytest suite under `automated_tests/`. These tests run actual project logic, actual models, actual datasets, and actual Flask routes.

Run all tests:

```bash
venv/bin/pytest automated_tests -v
```

Run each module separately:

```bash
venv/bin/pytest automated_tests/test_pipeline_selection.py -v
venv/bin/pytest automated_tests/test_image_upload.py -v
venv/bin/pytest automated_tests/test_resnet50_detection.py -v
venv/bin/pytest automated_tests/test_fasterrcnn_detection.py -v
venv/bin/pytest automated_tests/test_gradcam.py -v
venv/bin/pytest automated_tests/test_invalid_upload.py -v
```

### Real Functional Testing Results

```text
Pipeline Selection Module      : PASSED (7/7)
Image Upload Module            : PASSED (7/7)
ResNet50 Detection Module      : PASSED (7/7)
Faster R-CNN Detection Module  : PASSED (7/7)
Grad-CAM Module                : PASSED (7/7)
Invalid Upload Validation      : 6 PASSED, 1 FAILED

Overall:
41 PASSED
1 FAILED 
```


## Test Output Preview

| Combined Output | Individual Outputs |
|---|---|
| `test_reports/report.html` | `test_reports/individual/index.html` |

The individual output page is useful for module-wise screenshots because each area can be shown separately:

- Pipeline Selection - PASS
- Image Upload - PASS
- ResNet50 Detection - PASS
- Faster R-CNN Detection - PASS
- Grad-CAM Explainability - PASS
- Invalid Upload - FAIL 

## Datasets

The project works with several local dataset folders:

```text
dataset/Defect/
dataset/Non-Defect/
dataset/train/
dataset/test/
dataset/Grid Images/
dataset/Industrial Dataset/
dataset/Industrial_Detection/
dataset/new_industrial_test/
```

The structured pipeline is inspired by ELPV-style single-cell EL data. The industrial pipeline is designed around full-panel EL images and 12 industrial defect categories.

### Dataset Sources

The datasets used for this project were downloaded from the following public sources:

| Dataset | Used For | Source |
|---|---|---|
| ELPV Dataset: Electroluminescence images of defective and intact solar cells | Structured ResNet50 crack classification pipeline | S. Deitsch, V. Christlein, S. Berger, C. Buerhop-Lutz, A. Maier, F. Gallwitz, and C. Riess, GitHub Repository, 2019. [https://github.com/zaebayern/elpvdataset](https://github.com/zae-bayern/elpv-dataset) |
| PVEL-AD Electroluminescence PV Defect Dataset | Industrial Faster R-CNN defect detection pipeline | Programmer3, Kaggle Dataset, 2023. [https://www.kaggle.com/datasets/programmer3/pveladelectroluminescence-pv-defect-dataset/data](https://www.kaggle.com/datasets/programmer3/pvel-ad-electroluminescence-pv-defect-dataset/data) |

## Industrial Defect Categories

The industrial detector supports these classes:

```text
crack
finger_interruption
black_core
thick_line
corrosion
material_defect
broken_cell
short_circuit
star_crack
inactive_region
busbar_defect
junction_box_issue
```

## Output Fields

Typical analysis output includes:

| Field | Meaning |
|---|---|
| Prediction | `Defect` or `Non-Defect` |
| Confidence | Model confidence, capped for user-facing stability |
| Severity | Maintenance priority |
| Action | Clear, Recheck, Monitor, Inspect, or Replace |
| Recommendation | Human-readable maintenance instruction |
| Grad-CAM | Visual attention map |
| Defect type | Crack family or industrial defect family |
| Crack size | Micro/Macro or local crack scale |
| Power loss | Estimated percentage loss |
| History record | Saved analysis entry for dashboard and export |

