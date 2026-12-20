from fastapi.testclient import TestClient
from src.api import app, ml_models
from src.train import prepare_dataset, build_pipeline
from tests.test_train import _make_sample_df

client = TestClient(app)


def _setup_mock_pipeline():
    df = _make_sample_df(20)
    X_train, _, y_train, _ = prepare_dataset(df)
    pipeline = build_pipeline(X_train, n_estimators=5, random_state=42)
    pipeline.fit(X_train, y_train)
    ml_models["pipeline"] = pipeline


def test_health_endpoint():
    _setup_mock_pipeline()
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_endpoint_valid_payload():
    _setup_mock_pipeline()
    payload = {
        "latitude": 51.5074,
        "longitude": -0.1278,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 2.0,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data
    assert isinstance(data["predicted_price"], float)
    assert data["predicted_price"] > 0


def test_predict_endpoint_invalid_payload():
    _setup_mock_pipeline()
    response = client.post("/predict", json={"latitude": 51.5})
    assert response.status_code == 422
