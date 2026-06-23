import pytest

from conftest import assert_project_file, print_runtime, save_b64_image


WEIGHT_FILES = [
    "industrial_model.pth",
    "industrial_detector.pth",
    "industrial_detector_latest.pth",
]


@pytest.mark.dissertation
def test_model_load(project_root):
    import main

    classifier, class_names = main.load_industrial_pipeline_model()
    detector, detector_classes = main.load_industrial_detector_model()
    print_runtime("Industrial Model Load", ClassifierClasses=class_names, DetectorClasses=detector_classes)
    assert classifier is not None
    assert detector is not None


@pytest.mark.dissertation
def test_weight_validation(project_root):
    weights = [assert_project_file(project_root, name) for name in WEIGHT_FILES]
    print_runtime("Industrial Weights", Files=[path.name for path in weights], Sizes=[path.stat().st_size for path in weights])
    assert all(path.stat().st_size > 0 for path in weights)


@pytest.mark.dissertation
def test_image_load(industrial_image):
    from PIL import Image

    image = Image.open(industrial_image).convert("RGB")
    print_runtime("Industrial Image Load", Image=industrial_image.name, Resolution=image.size, SizeBytes=industrial_image.stat().st_size)
    assert image.size[0] > 0
    assert image.size[1] > 0


@pytest.mark.dissertation
def test_detection(industrial_pipeline_result):
    print_runtime(
        "Industrial Detection",
        Prediction=industrial_pipeline_result["prediction"],
        DetectedDefects=len(industrial_pipeline_result.get("industrial_regions") or []),
        Source=industrial_pipeline_result["detection_source"],
    )
    assert industrial_pipeline_result["success"] is True
    assert industrial_pipeline_result["detection_source"] in {"faster_rcnn", "faster_rcnn_empty", "cv_fallback", "skipped"}


@pytest.mark.dissertation
def test_bounding_boxes(industrial_pipeline_result):
    regions = industrial_pipeline_result.get("industrial_regions") or []
    print_runtime("Bounding Boxes", Count=len(regions), Boxes=[region.get("bbox") for region in regions])
    assert isinstance(regions, list)
    if industrial_pipeline_result["is_defect"]:
        assert regions, "Defect industrial image should produce at least one localized region."
    for region in regions:
        x, y, width, height = region["bbox"]
        assert width > 0
        assert height > 0


@pytest.mark.dissertation
def test_output_validation(industrial_pipeline_result):
    regions = industrial_pipeline_result.get("industrial_regions") or []
    confidences = [region.get("score") for region in regions]
    print_runtime(
        "Industrial Output",
        DefectType=industrial_pipeline_result.get("defect_type"),
        Confidence=industrial_pipeline_result["confidence"],
        RegionConfidences=confidences,
        PowerLoss=industrial_pipeline_result.get("power_loss"),
    )
    assert industrial_pipeline_result["prediction"] in {"Defect", "Non-Defect"}
    assert industrial_pipeline_result["confidence"].endswith("%")
    assert "industrial_features" in industrial_pipeline_result


@pytest.mark.dissertation
def test_result_saving(industrial_pipeline_result, industrial_image, tmp_path):
    attention = save_b64_image(
        industrial_pipeline_result["attention_b64"],
        tmp_path / f"{industrial_image.stem}_fasterrcnn_attention.png",
    )
    measurement = save_b64_image(
        industrial_pipeline_result["feature_b64"],
        tmp_path / f"{industrial_image.stem}_fasterrcnn_measurement.png",
    )
    print_runtime("Industrial Result Saving", Attention=attention, Measurement=measurement)
    assert attention.exists()
    assert measurement.exists()
