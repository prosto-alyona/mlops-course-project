import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/app/models/model.pkl"))
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Файл модели не найден по пути: {MODEL_PATH}")
    with open(MODEL_PATH, "rb") as f:
        ml_models["pipeline"] = pickle.load(f)
    print(f"Модель успешно загружена из {MODEL_PATH}")
    yield
    ml_models.clear()

app = FastAPI(title="Airbnb Price Prediction API", lifespan=lifespan)

class ListingFeatures(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str

class PredictionResponse(BaseModel):
    predicted_price: float

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in ml_models}

@app.post("/predict", response_model=PredictionResponse)
def predict(features: ListingFeatures):
    if "pipeline" not in ml_models:
        raise HTTPException(status_code=503, detail="Модель не загружена")

    input_df = pd.DataFrame([features.model_dump()])
    prediction = ml_models["pipeline"].predict(input_df)[0]
    return PredictionResponse(predicted_price=round(float(prediction), 2))
