from pathlib import Path

import pytest

from conftest import INVALID_SUFFIXES, print_runtime


@pytest.fixture()
def invalid_files(tmp_path):
    files = {}
    for suffix in INVALID_SUFFIXES:
        path = tmp_path / f"invalid{suffix}"
        path.write_bytes(b"not an image")
        files[suffix] = path
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    files["empty"] = empty
    return files


def upload_invalid(client, path: Path):
    return client.post(
        "/api/analyze",
        data={"image": (path.open("rb"), path.name), "automation_source": "scheduler"},
        content_type="multipart/form-data",
    )


@pytest.mark.dissertation
def test_pdf_upload(logged_in_client, invalid_files):
    response = upload_invalid(logged_in_client, invalid_files[".pdf"])
    data = response.get_json()
    print_runtime("PDF Upload", Status=response.status_code, Error=data.get("error"))
    assert response.status_code == 400
    assert "Invalid type" in data["error"]


@pytest.mark.dissertation
def test_txt_upload(logged_in_client, invalid_files):
    response = upload_invalid(logged_in_client, invalid_files[".txt"])
    data = response.get_json()
    print_runtime("TXT Upload", Status=response.status_code, Error=data.get("error"))
    assert response.status_code == 400
    assert "Invalid type" in data["error"]


@pytest.mark.dissertation
def test_docx_upload(logged_in_client, invalid_files):
    response = upload_invalid(logged_in_client, invalid_files[".docx"])
    data = response.get_json()
    print_runtime("DOCX Upload", Status=response.status_code, Error=data.get("error"))
    assert response.status_code == 400
    assert "Invalid type" in data["error"]


@pytest.mark.dissertation
def test_empty_file(logged_in_client, invalid_files):
    response = upload_invalid(logged_in_client, invalid_files["empty"])
    data = response.get_json()
    print_runtime("Empty File", Status=response.status_code, Error=data.get("error"))
    assert response.status_code == 500
    assert data["success"] is False


@pytest.mark.dissertation
def test_unsupported_format(logged_in_client, invalid_files):
    statuses = {}
    for suffix in INVALID_SUFFIXES:
        response = upload_invalid(logged_in_client, invalid_files[suffix])
        statuses[suffix] = response.status_code
    print_runtime("Unsupported Format", Statuses=statuses)
    assert all(status == 400 for status in statuses.values())


@pytest.mark.dissertation
def test_error_handling(logged_in_client, invalid_files):
    errors = []
    for key, path in invalid_files.items():
        response = upload_invalid(logged_in_client, path)
        errors.append((key, response.status_code, response.get_json().get("error")))
    print_runtime("Error Handling", Errors=errors)
    assert len(errors) == 4
    assert all(error for _, _, error in errors)


@pytest.mark.dissertation
def test_error_message_validation_intentional_failure(logged_in_client, invalid_files):
    response = upload_invalid(logged_in_client, invalid_files[".pdf"])
    data = response.get_json()
    print_runtime("Intentional Failure", Status=response.status_code, ActualError=data.get("error"), ExpectedError="Upload successful")
    assert response.status_code == 400
    assert data["error"] == "Upload successful"
