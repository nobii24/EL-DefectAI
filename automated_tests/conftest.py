from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
INVALID_SUFFIXES = {".pdf", ".txt", ".docx"}

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def sample_images(project_root: Path) -> list[Path]:
    roots = [
        project_root / "dataset",
        project_root / "test",
        project_root / "Results",
    ]
    images: list[Path] = []
    for root in roots:
        if root.exists():
            images.extend(
                path
                for path in root.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
    assert images, "No real dataset/test/Results images found."
    return sorted(images)


@pytest.fixture(scope="session")
def local_image(project_root: Path) -> Path:
    candidates = list((project_root / "dataset" / "Defect").glob("*.png"))
    candidates += list((project_root / "dataset" / "Non-Defect").glob("*.png"))
    assert candidates, "No local EL PNG images found in dataset/Defect or dataset/Non-Defect."
    return sorted(candidates)[0]


@pytest.fixture(scope="session")
def png_image(sample_images: list[Path]) -> Path:
    return first_image(sample_images, {".png"})


@pytest.fixture(scope="session")
def jpg_image(sample_images: list[Path]) -> Path:
    return first_image(sample_images, {".jpg", ".jpeg"})


@pytest.fixture(scope="session")
def industrial_image(project_root: Path) -> Path:
    roots = [
        project_root / "dataset" / "Industrial Dataset",
        project_root / "dataset" / "Industrial_Detection" / "JPEGImages",
        project_root / "dataset" / "new_industrial_test",
    ]
    candidates: list[Path] = []
    for root in roots:
        if root.exists():
            candidates.extend(
                path
                for path in root.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
    assert candidates, "No real industrial EL images found."
    return sorted(candidates)[0]


@pytest.fixture(scope="session")
def server_app(project_root: Path):
    os.chdir(project_root)
    if "server" in sys.modules:
        server = sys.modules["server"]
    else:
        with patch("database.init_db", lambda: print("[TEST] Database startup skipped.")), \
             patch("scheduler.start_scheduler", lambda app: print("[TEST] Scheduler startup skipped.")):
            import server

    server.app.config.update(TESTING=True, WTF_CSRF_ENABLED=False)
    return server.app


@pytest.fixture()
def logged_in_client(server_app):
    client = server_app.test_client()
    with client.session_transaction() as session:
        session["user_id"] = 1
        session["username"] = "pytest_user"
        session["role"] = "engineer"
        session["email"] = "pytest@example.com"
    return client


@pytest.fixture(scope="session")
def local_pipeline_result(local_image: Path):
    import main

    with Image.open(local_image) as image:
        result = main.run_flask_pipeline(
            image.convert("RGB"),
            local_image.name,
            save_hist=False,
            username="pytest_user",
        )
    assert result["success"], result
    print_runtime(
        "ResNet50 Detection",
        Image=local_image.name,
        Prediction=result["prediction"],
        Confidence=result["confidence"],
        Severity=result["severity"],
        Action=result["action"],
    )
    return result


@pytest.fixture(scope="session")
def industrial_pipeline_result(industrial_image: Path):
    import main

    with Image.open(industrial_image) as image:
        result = main.run_industrial_pipeline(
            image.convert("RGB"),
            industrial_image.name,
            save_hist=False,
            username="pytest_user",
        )
    assert result["success"], result
    print_runtime(
        "Faster R-CNN Industrial Detection",
        Image=industrial_image.name,
        Prediction=result["prediction"],
        Confidence=result["confidence"],
        DetectionSource=result["detection_source"],
        DetectedDefects=len(result.get("industrial_regions") or []),
    )
    return result


def first_image(paths: list[Path], suffixes: set[str]) -> Path:
    for path in paths:
        if path.suffix.lower() in suffixes:
            return path
    raise AssertionError(f"No image found for suffixes: {sorted(suffixes)}")


def image_details(path: Path) -> dict[str, object]:
    with Image.open(path) as image:
        return {
            "filename": path.name,
            "resolution": image.size,
            "format": image.format,
            "mode": image.mode,
            "file_size": path.stat().st_size,
        }


def assert_project_file(project_root: Path, relative_path: str) -> Path:
    path = project_root / relative_path
    assert path.exists(), f"Required project file missing: {relative_path}"
    assert path.is_file(), f"Expected file, got directory: {relative_path}"
    assert path.stat().st_size > 0, f"Required file is empty: {relative_path}"
    return path


def save_b64_image(encoded: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(base64.b64decode(encoded))
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    return output_path


def image_to_upload(path: Path):
    return io.BytesIO(path.read_bytes()), path.name


def print_runtime(title: str, **values: object) -> None:
    print(f"\n[{title}]")
    for key, value in values.items():
        print(f"{key}: {value}")
