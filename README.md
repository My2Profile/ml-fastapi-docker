# Iris ML system: FastAPI, Docker, Streamlit and MLflow

A Logistic Regression classifier trained on the Iris dataset.
- **Practical Task 6:** the model is served by a FastAPI app and packaged with Docker.
- **SIS-3:** a Streamlit front end and MLflow experiment tracking and model registry are added.

```
train.py ──► MLflow: experiment "iris-classification" (params, metrics, model per run)
   │              └─► Model Registry: "iris-classifier", versions 1, 2, ... (alias "champion")
   ▼
model.joblib ──► FastAPI (main.py) ◄── HTTP ── Streamlit (app.py)
                     └── Docker (Dockerfile; docker-compose.yml runs API + front end)
```

## Screenshots
**Streamlit front end** (running in Docker Compose, calling the API at `http://api:8000`). The page shows all three species ranked by probability:

![Streamlit prediction](docs/streamlit-prediction.png)

**FastAPI Swagger UI** (`/docs`, served from the Docker container):

![Swagger docs](docs/api-swagger-docs.png)

**MLflow experiment `iris-classification`:** four training runs, one per value of `C`. The best run (`C=10`) is linked to the registered model:

![MLflow runs](docs/mlflow-runs.png)

![MLflow logged models](docs/mlflow-logged-models.png)

**MLflow Model Registry:** `iris-classifier` version 1 with the alias `champion`, registered from run `logreg_C=10.0`:

![Registered models](docs/mlflow-registered-models.png)

![Registry version 1](docs/mlflow-registry-version1.png)

## Files
| File | Role |
|---|---|
| `train.py` | Trains 4 models (different `C`), logs each run to MLflow, registers the best, saves `model.joblib` |
| `main.py` | FastAPI app: `GET /` (status and model version), `POST /predict` |
| `app.py` | Streamlit page: sliders, calls `POST /predict`, shows the species and confidence |
| `model.joblib` | The saved model used by the API |
| `requirements.txt` | API dependencies (used by the Docker image) |
| `requirements-dev.txt` | Adds MLflow, Streamlit and requests for local development |
| `Dockerfile`, `Dockerfile.frontend`, `docker-compose.yml` | Containers for the API and the front end |

## 1. Set up
```bash
uv venv --python 3.12
.venv\Scripts\activate
uv pip install -r requirements-dev.txt
```

## 2. Train and track with MLflow
```bash
python train.py
```
Each value of `C` (0.01, 0.1, 1, 10) is one MLflow run that logs:
- **parameters:** model type, `C`, `max_iter`, `test_size`;
- **metrics:** accuracy and macro F1 on the test set;
- **artifacts:** the MLflow model (with signature and input example), plus `model.joblib` on the best run.

The best run is registered in the **Model Registry** as `iris-classifier` (a new version on every training run) and gets the alias `champion`.

Open the MLflow UI:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Then go to http://127.0.0.1:5000. "Experiments" shows the runs and "Models" shows the registered versions.

## 3. Run the API
```bash
uvicorn main:app --reload
```
- http://127.0.0.1:8000/ returns `{"message": "ML API is running", "model_version": "iris-classifier v1"}`
- http://127.0.0.1:8000/docs is the Swagger UI for testing `POST /predict`

Example request and response:
```json
{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
```
```json
{"prediction": "setosa", "probability": 0.996, "model_version": "iris-classifier v1"}
```

## 4. Run the front end
With the API running, in a second terminal:
```bash
streamlit run app.py
```
Open http://localhost:8501, move the sliders and click **Predict**.

## 5. Run everything with Docker
Only the API:
```bash
docker build -t iris-api .
docker run -p 8000:8000 iris-api
```
API and front end together:
```bash
docker compose up --build
```
The API is at http://localhost:8000/docs and the front end at http://localhost:8501. Inside Compose, the front end reaches the API at `http://api:8000`.
