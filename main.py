"""FastAPI service that serves the Iris model saved by train.py."""
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

artifact = joblib.load("model.joblib")
model, classes = artifact["model"], artifact["classes"]
model_version = artifact.get("version", "unknown")  # e.g. "iris-classifier v3" from the MLflow registry

app = FastAPI(title="Iris ML API")


class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/")
def root():
    return {"message": "ML API is running", "model_version": model_version}


@app.post("/predict")
def predict(f: IrisFeatures):
    x = [[f.sepal_length, f.sepal_width, f.petal_length, f.petal_width]]
    idx = int(model.predict(x)[0])
    proba = model.predict_proba(x)[0]
    # every class with its probability, highest first
    ranked = sorted(
        ({"species": c, "probability": round(float(p), 3)} for c, p in zip(classes, proba)),
        key=lambda r: r["probability"],
        reverse=True,
    )
    return {
        "prediction": classes[idx],
        "probability": round(float(proba[idx]), 3),
        "all_probabilities": ranked,
        "model_version": model_version,
    }
