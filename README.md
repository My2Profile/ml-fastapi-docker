# Iris ML system: FastAPI, Docker, Streamlit and MLflow

A Logistic Regression classifier trained on the Iris dataset.
- **Practical Task 6:** the model is served by a FastAPI app and packaged with Docker.
- **SIS-3:** a Streamlit front end and MLflow experiment tracking and model registry are added.
- **Practical Task 7:** a SQLite batch pipeline stores Iris inputs and predictions and runs every five minutes.

```
train.py ──► MLflow: experiment "iris-classification" (params, metrics, model per run)
   │              └─► Model Registry: "iris-classifier", versions 1, 2, ... (alias "champion")
   ▼
model.joblib ──► FastAPI (main.py) ◄── HTTP ── Streamlit (app.py)
                     └── Docker (Dockerfile; docker-compose.yml runs API + front end)

input_data (SQLite) ──► batch_predict.py ──► predictions (SQLite)
                              ▲
                        scheduler.py (every 5 minutes)
```

## Practical Task 7: batch prediction

The batch pipeline reuses `model.joblib` and stores its data in `predictions.db`.
The first run creates the `input_data` and `predictions` tables and inserts three
example Iris rows. Each input ID gets one prediction, with an ISO UTC timestamp.
The batch job only processes rows that do not already have a prediction.

Run one batch immediately:

```bash
python batch_predict.py
```

Start the scheduler to run once immediately and then every five minutes. Keep
this terminal open; press Ctrl+C to stop it:

```bash
python scheduler.py
```

To inspect the results with Python:

```bash
python -c "import sqlite3; c=sqlite3.connect('predictions.db'); print(c.execute('SELECT * FROM predictions').fetchall()); c.close()"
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
| `batch_predict.py` | Creates the SQLite tables, seeds example inputs, and stores predictions for new rows |
| `scheduler.py` | Runs the batch prediction job immediately and then every five minutes |
| `predictions.db` | SQLite input and prediction tables; created automatically and ignored by Git |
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
