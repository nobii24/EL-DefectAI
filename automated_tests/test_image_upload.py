import pytest

from conftest import IMAGE_SUFFIXES, image_details, image_to_upload, print_runtime, save_b64_image


@pytest.mark.dissertation
def test_png_upload(logged_in_client, png_image):
    details = image_details(png_image)
    response = logged_in_client.post(
        "/api/analyze",
        data={"image": image_to_upload(png_image), "automation_source": "scheduler"},
        content_type="multipart/form-data",
    )
    print_runtime("PNG Upload", **details, Status=response.status_code)
    assert response.status_code == 200
    assert response.get_json()["success"] is True


@pytest.mark.dissertation
def test_jpg_upload(logged_in_client, jpg_image):
    details = image_details(jpg_image)
    response = logged_in_client.post(
        "/api/industrial-analyze",
        data={"image": image_to_upload(jpg_image), "automation_source": "scheduler"},
        content_type="multipart/form-data",
    )
    print_runtime("JPG Upload", **details, Status=response.status_code)
    assert response.status_code == 200
    assert response.get_json()["success"] is True


@pytest.mark.dissertation
def test_el_image_upload(logged_in_client, local_image):
    details = image_details(local_image)
    response = logged_in_client.post(
        "/api/analyze",
        data={"image": image_to_upload(local_image), "automation_source": "scheduler"},
        content_type="multipart/form-data",
    )
    data = response.get_json()
    print_runtime("EL Image Upload", **details, Prediction=data.get("prediction"), Confidence=data.get("confidence"))
    assert data["success"] is True
    assert data["image_name"] == local_image.name


@pytest.mark.dissertation
def test_path_validation(local_image, project_root):
    resolved = local_image.resolve()
    print_runtime("Path Validation", Path=resolved)
    assert project_root.resolve() in resolved.parents


@pytest.mark.dissertation
def test_image_format_validation(local_image):
    details = image_details(local_image)
    print_runtime("Format Validation", **details)
    assert local_image.suffix.lower() in IMAGE_SUFFIXES
    assert details["format"] in {"PNG", "JPEG"}


@pytest.mark.dissertation
def test_preview_generation(logged_in_client, local_image, tmp_path):
    response = logged_in_client.post(
        "/api/analyze",
        data={"image": image_to_upload(local_image), "automation_source": "scheduler"},
        content_type="multipart/form-data",
    )
    data = response.get_json()
    preview_path = save_b64_image(data["heatmap_b64"], tmp_path / f"{local_image.stem}_preview.png")
    print_runtime("Preview Generation", Image=local_image.name, PreviewBytes=preview_path.stat().st_size)
    assert data["heatmap_b64"]
    assert preview_path.exists()


@pytest.mark.dissertation
def test_upload_success(logged_in_client, local_image):
    response = logged_in_client.post(
        "/api/analyze",
        data={"image": image_to_upload(local_image), "automation_source": "scheduler"},
        content_type="multipart/form-data",
    )
    data = response.get_json()
    print_runtime("Upload Success", Image=data.get("image_name"), Success=data.get("success"), Prediction=data.get("prediction"))
    assert response.status_code == 200
    assert data["success"] is True
