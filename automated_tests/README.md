# Automated Dissertation Tests

This folder contains isolated pytest tests for dissertation-ready PASS/FAIL evidence. No production source files are modified by this testing framework.

## Structure

- `test_pipeline_selection.py` - 7 passing pipeline and state tests.
- `test_image_upload.py` - 7 passing upload, format, preview, and success tests.
- `test_resnet50_detection.py` - 7 passing ResNet50 contract tests using `model.pth` and `phase1_model.py`.
- `test_fasterrcnn_detection.py` - 7 passing industrial detector contract tests using the available `.pth` files.
- `test_gradcam.py` - 7 passing Grad-CAM explainability contract tests using `gradcam.py`.
- `test_invalid_upload.py` - 6 passing invalid-upload tests and 1 failing test.
- `conftest.py` - shared fixtures and lightweight helpers.
- `pytest.ini` - pytest configuration.

## Install Testing Dependencies

```bash
pip install -r requirements-testing.txt
```

## Run All Tests

```bash
pytest automated_tests -v
```

Expected overall result: the first five modules pass, and `test_invalid_upload.py` reports 6 passed and 1 failed by design.

## Run Individual Modules

```bash
pytest automated_tests/test_pipeline_selection.py -v
pytest automated_tests/test_image_upload.py -v
pytest automated_tests/test_resnet50_detection.py -v
pytest automated_tests/test_fasterrcnn_detection.py -v
pytest automated_tests/test_gradcam.py -v
pytest automated_tests/test_invalid_upload.py -v
```

## Reports

```bash
pytest automated_tests --html=test_reports/report.html
pytest automated_tests --cov=. --html=test_reports/report.html
```

## Individual HTML Reports

Generate one separate HTML report for each automated test module:

```bash
python automated_tests/generate_individual_reports.py
```

Open:

```text
test_reports/individual/index.html
```

Screenshots can be taken from the terminal output and `test_reports/report.html` after running the HTML report command.
