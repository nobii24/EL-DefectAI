import pytest

from conftest import assert_project_file, print_runtime, save_b64_image


@pytest.mark.dissertation
def test_model_load(project_root):
    import main

    model, class_names = main.load_pipeline_model()
    print_runtime("ResNet50 Model Load", Model="model.pth", Classes=class_names, Device=main.DEVICE)
    assert model is not None
    assert "Defect" in class_names


@pytest.mark.dissertation
def test_weight_file_exists(project_root):
    weights = assert_project_file(project_root, "model.pth")
    print_runtime("ResNet50 Weights", File=weights.name, SizeBytes=weights.stat().st_size)
    assert weights.stat().st_size > 0


@pytest.mark.dissertation
def test_image_preprocessing(local_image):
    from PIL import Image
    import main

    image = Image.open(local_image).convert("RGB")
    tensor = main.preprocess(image).unsqueeze(0).to(main.DEVICE)
    print_runtime("Image Preprocessing", Image=local_image.name, TensorShape=tuple(tensor.shape), Device=tensor.device)
    assert tuple(tensor.shape) == (1, 3, main.IMG_SIZE, main.IMG_SIZE)


@pytest.mark.dissertation
def test_prediction(local_pipeline_result):
    print_runtime("Prediction", Prediction=local_pipeline_result["prediction"])
    assert local_pipeline_result["prediction"] in {"Defect", "Non-Defect"}


@pytest.mark.dissertation
def test_confidence_score(local_pipeline_result):
    print_runtime("Confidence Score", Confidence=local_pipeline_result["confidence"], Raw=local_pipeline_result["confidence_raw"])
    assert 0.0 <= local_pipeline_result["confidence_raw"] <= 1.0
    assert local_pipeline_result["confidence"].endswith("%")


@pytest.mark.dissertation
def test_severity_and_recommendation(local_pipeline_result):
    print_runtime(
        "Severity Recommendation",
        Severity=local_pipeline_result["severity"],
        Action=local_pipeline_result["action"],
        Recommendation=local_pipeline_result["recommendation"],
    )
    assert local_pipeline_result["severity"] in {"None", "Uncertain", "Low", "Medium", "High"}
    assert local_pipeline_result["action"]
    assert local_pipeline_result["recommendation"]


@pytest.mark.dissertation
def test_result_saving(local_pipeline_result, local_image, tmp_path):
    output = save_b64_image(local_pipeline_result["heatmap_b64"], tmp_path / f"{local_image.stem}_resnet50_heatmap.png")
    print_runtime("Result Saving", SavedFile=output, SizeBytes=output.stat().st_size)
    assert output.exists()
    assert output.suffix == ".png"
