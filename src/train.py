import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def get_s3_client():
    key_id = os.getenv("KEY_ID")
    access_key = os.getenv("ACCESS_KEY")
    endpoint_url = os.getenv("S3_ENDPOINT", "https://storage." + "yandexcloud.net")
    region_name = os.getenv("S3_REGION", "ru-central1")

    if not key_id or not access_key:
        raise ValueError("Не заданы переменные окружения KEY_ID и/или ACCESS_KEY")

    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=key_id,
        aws_secret_access_key=access_key,
        region_name=region_name,
    )


def read_data(bucket: str, key: str, local_path: Path | None = None) -> pd.DataFrame:
    try:
        s3 = get_s3_client()
        response = s3.get_object(Bucket=bucket, Key=key)
        print(f"Данные успешно загружены из s3://{bucket}/{key}")
        return pd.read_csv(response["Body"])
    except (BotoCoreError, ClientError, OSError, ValueError) as e:
        if local_path is None or not Path(local_path).exists():
            raise e
        print(f"Ошибка S3 ({type(e).__name__}). Переход к локальному файлу {local_path}...")
        return pd.read_csv(local_path)


def prepare_dataset(df: pd.DataFrame):
    q_99 = df["price"].quantile(0.99)
    df_filtered = df[df["price"] <= q_99].copy()

    y = df_filtered["price"]
    X = df_filtered.drop(columns=["price", "snapshot_date", "listing_id"], errors="ignore")
    return train_test_split(X, y, test_size=0.2, random_state=42)


def build_pipeline(X: pd.DataFrame, **model_params) -> Pipeline:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    params = {"random_state": 42, "n_estimators": 100, **model_params}
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(**params)),
        ]
    )


def main():
    s3_bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    s3_key = os.getenv("S3_KEY", "prepared/train.csv")
    local_path = Path(os.getenv("LOCAL_DATA_PATH", "data/train.csv"))
    model_path = Path(os.getenv("MODEL_PATH", "/app/models/model.pkl"))

    df = read_data(s3_bucket, s3_key, local_path)
    print(f"Размер загруженного датасета: {df.shape}")

    X_train, X_test, y_train, y_test = prepare_dataset(df)
    print(f"Train: {X_train.shape[0]} строк, Test: {X_test.shape[0]} строк")

    pipeline = build_pipeline(X_train)
    print("Запуск обучения Pipeline...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"Оценка на тесте -> MAE: {mae:.4f}, R2: {r2:.4f}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Модель успешно сохранена в {model_path}")


if __name__ == "__main__":
    main()
