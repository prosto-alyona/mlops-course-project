import pandas as pd
from sklearn.pipeline import Pipeline
from src.train import prepare_dataset, build_pipeline


def _make_sample_df(n: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "listing_id": range(1, n + 1),
            "snapshot_date": ["2026-03-01"] * n,
            "latitude": [51.50 + i * 0.001 for i in range(n)],
            "longitude": [-0.12 - i * 0.001 for i in range(n)],
            "accommodates": [2 + (i % 4) for i in range(n)],
            "bathrooms": [1.0] * n,
            "bedrooms": [1.0] * n,
            "beds": [1.0] * n,
            "minimum_nights": [2.0] * n,
            "neighbourhood_cleansed": ["Westminster" if i % 2 == 0 else "Camden" for i in range(n)],
            "property_type": ["Entire rental unit"] * n,
            "room_type": ["Entire home/apt"] * n,
            "price": [100.0 + i * 10 for i in range(n)],
        }
    )


def test_prepare_dataset_shapes_and_columns():
    df = _make_sample_df(20)
    X_train, X_test, y_train, y_test = prepare_dataset(df)

    assert 0 < len(X_train) + len(X_test) <= len(df)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    for col in ("price", "snapshot_date", "listing_id"):
        assert col not in X_train.columns


def test_build_pipeline_fit_and_predict():
    df = _make_sample_df(20)
    X_train, X_test, y_train, _ = prepare_dataset(df)

    pipeline = build_pipeline(X_train, n_estimators=5, random_state=42)
    assert isinstance(pipeline, Pipeline)

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    assert len(preds) == len(X_test)
    assert all(p > 0 for p in preds)
