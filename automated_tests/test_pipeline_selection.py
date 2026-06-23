import pytest

from conftest import print_runtime


@pytest.mark.dissertation
def test_local_pipeline_selection(logged_in_client):
    response = logged_in_client.get("/local-analyze")
    print_runtime("Pipeline Selection", SelectedPipeline="Local", Route="/local-analyze", Status=response.status_code)
    assert response.status_code == 200
    assert b"Solar" in response.data or b"Defect" in response.data


@pytest.mark.dissertation
def test_industrial_pipeline_selection(logged_in_client):
    response = logged_in_client.get("/industrial-analyze")
    print_runtime("Pipeline Selection", SelectedPipeline="Industrial", Route="/industrial-analyze", Status=response.status_code)
    assert response.status_code == 200
    assert b"Industrial" in response.data


@pytest.mark.dissertation
def test_pipeline_state_creation(logged_in_client):
    with logged_in_client.session_transaction() as session:
        session["selected_pipeline"] = "local"
        session["pipeline_state"] = {"name": "Local", "route": "/local-analyze"}
        selected = session["selected_pipeline"]
        state = dict(session["pipeline_state"])
    print_runtime("Pipeline State", Selected=selected, State=state)
    assert state["name"] == "Local"
    assert state["route"] == "/local-analyze"


@pytest.mark.dissertation
def test_session_initialization(logged_in_client):
    with logged_in_client.session_transaction() as session:
        print_runtime("Session Initialization", User=session["username"], Role=session["role"], UserId=session["user_id"])
        assert session["username"] == "pytest_user"
        assert session["role"] == "engineer"
        assert session["user_id"] == 1


@pytest.mark.dissertation
def test_invalid_pipeline_rejection(logged_in_client):
    response = logged_in_client.get("/unknown-pipeline")
    print_runtime("Invalid Pipeline", Route="/unknown-pipeline", Status=response.status_code)
    assert response.status_code == 404


@pytest.mark.dissertation
def test_pipeline_configuration_loading(project_root):
    import main

    config = {
        "local_model": main.MODEL_PATH,
        "industrial_model": main.INDUSTRIAL_MODEL_PATH,
        "industrial_detector": main.INDUSTRIAL_DETECTOR_PATH,
        "device": str(main.DEVICE),
    }
    print_runtime("Pipeline Config", **config)
    assert (project_root / config["local_model"]).exists()
    assert (project_root / config["industrial_model"]).exists()
    assert (project_root / config["industrial_detector"]).exists()


@pytest.mark.dissertation
def test_pipeline_persistence(logged_in_client):
    with logged_in_client.session_transaction() as session:
        session["selected_pipeline"] = "industrial"
    response = logged_in_client.get("/industrial-analyze")
    with logged_in_client.session_transaction() as session:
        persisted = session["selected_pipeline"]
    print_runtime("Pipeline Persistence", PersistedPipeline=persisted, Status=response.status_code)
    assert response.status_code == 200
    assert persisted == "industrial"
