# ML model with FastAPI and Docker

A Logistic Regression classifier trained on the Iris dataset, served as an API with FastAPI and packaged with Docker.

## Files
- `train.py`: trains the model and saves `model.joblib`
- `main.py`: FastAPI app (`GET /`, `POST /predict`)
- `model.joblib`: saved model
- `requirements.txt`: dependencies
- `Dockerfile`: container instructions

## Run locally
```bash
pip install -r requirements.txt
python train.py
uvicorn main:app --reload
```
Open http://127.0.0.1:8000/docs to test in Swagger.

## Run with Docker
```bash
docker build -t iris-api .
docker run -p 8000:8000 iris-api
```
Then open http://localhost:8000/docs.

## Example request
`POST /predict`
```json
{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
```
Response:
```json
{"prediction": "setosa", "probability": 0.98}
```
