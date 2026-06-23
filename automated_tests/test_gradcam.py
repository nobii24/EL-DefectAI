import pytest

from conftest import print_runtime


@pytest.fixture(scope="module")
def gradcam_output(local_image, tmp_path_factory):
    import gradcam
    from model_utils import load_checkpoint

    model, class_names, backbone = load_checkpoint(gradcam.MODEL_PATH, gradcam.DEVICE)
    pil_image, tensor = gradcam.load_image(local_image)
    cam_runner = gradcam.GradCAM(model)
    cam, pred_idx, probs = cam_runner.generate(tensor)
    overlay = gradcam.apply_heatmap(pil_image, cam)
    output_dir = tmp_path_factory.mktemp("gradcam_outputs")
    output_path = output_dir / f"gradcam_result_{local_image.stem}.png"
    from PIL import Image

    Image.fromarray(overlay).save(output_path)
    print_runtime(
        "Grad-CAM",
        Image=local_image.name,
        Backbone=backbone,
        Prediction=class_names[pred_idx],
        Confidence=f"{float(probs[pred_idx]) * 100:.2f}%",
        HeatmapFile=output_path,
        OutputDimensions=overlay.shape,
    )
    return {
        "module": gradcam,
        "class_names": class_names,
        "pil_image": pil_image,
        "tensor": tensor,
        "cam_runner": cam_runner,
        "cam": cam,
        "pred_idx": pred_idx,
        "probs": probs,
        "overlay": overlay,
        "output_path": output_path,
    }


@pytest.mark.dissertation
def test_module_load(gradcam_output):
    print_runtime("Grad-CAM Module Load", Module=gradcam_output["module"].__name__)
    assert hasattr(gradcam_output["module"], "GradCAM")


@pytest.mark.dissertation
def test_heatmap_generation(gradcam_output):
    cam = gradcam_output["cam"]
    print_runtime("Heatmap Generation", Shape=cam.shape, Min=float(cam.min()), Max=float(cam.max()))
    assert cam.ndim == 2
    assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0


@pytest.mark.dissertation
def test_heatmap_overlay(gradcam_output):
    overlay = gradcam_output["overlay"]
    print_runtime("Heatmap Overlay", Shape=overlay.shape, Dtype=overlay.dtype)
    assert overlay.ndim == 3
    assert overlay.shape[2] == 3


@pytest.mark.dissertation
def test_activation_extraction(gradcam_output):
    runner = gradcam_output["cam_runner"]
    print_runtime("Activation Extraction", ActivationsShape=tuple(runner.activations.shape), GradientsShape=tuple(runner.gradients.shape))
    assert runner.activations is not None
    assert runner.gradients is not None


@pytest.mark.dissertation
def test_output_validation(gradcam_output):
    probs = gradcam_output["probs"]
    pred_idx = gradcam_output["pred_idx"]
    print_runtime("Grad-CAM Output", PredictionIndex=pred_idx, Probabilities=[float(p) for p in probs])
    assert 0 <= pred_idx < len(probs)
    assert abs(float(probs.sum()) - 1.0) < 0.01


@pytest.mark.dissertation
def test_visualization_save(gradcam_output):
    output = gradcam_output["output_path"]
    print_runtime("Visualization Save", HeatmapSaved=output, SizeBytes=output.stat().st_size)
    assert output.exists()
    assert output.stat().st_size > 0


@pytest.mark.dissertation
def test_file_validation(gradcam_output):
    output = gradcam_output["output_path"]
    print_runtime("File Validation", GeneratedFile=output.name, Suffix=output.suffix)
    assert output.suffix == ".png"
    assert output.name.startswith("gradcam_result_")
