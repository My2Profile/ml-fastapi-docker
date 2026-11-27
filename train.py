"""Train Iris classifiers, track every run with MLflow, register the best one,
and save it as model.joblib for the FastAPI service."""
import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

MODEL_NAME = "iris-classifier"
mlflow.set_tracking_uri("sqlite:///mlflow.db")  # runs and the model registry live in this local database
mlflow.set_experiment("iris-classification")    # created on first use

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target
)

# 1. Experiment tracking: one MLflow run per hyperparameter value
best = None
for C in [0.01, 0.1, 1.0, 10.0]:
    with mlflow.start_run(run_name=f"logreg_C={C}") as run:
        model = LogisticRegression(C=C, max_iter=1000).fit(X_train, y_train)
        pred = model.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, pred),
            "f1_macro": f1_score(y_test, pred, average="macro"),
        }
        mlflow.log_params({"model": "LogisticRegression", "C": C, "max_iter": 1000, "test_size": 0.2})
        mlflow.log_metrics(metrics)
        info = mlflow.sklearn.log_model(
            model, name="model", signature=infer_signature(X_train, pred), input_example=X_train[:2]
        )
        print(f"C={C:<5} accuracy={metrics['accuracy']:.3f} f1_macro={metrics['f1_macro']:.3f}")
        if best is None or metrics["f1_macro"] > best["f1_macro"]:
            best = {**metrics, "C": C, "model": model, "uri": info.model_uri, "run_id": run.info.run_id}

# 2. Model registry: register the best run's model as a new version, mark it "champion"
version = mlflow.register_model(best["uri"], MODEL_NAME).version
MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version)
print(f"best: C={best['C']} f1_macro={best['f1_macro']:.3f} -> registered {MODEL_NAME} version {version}")

# 3. Save the same model for the API, and attach that file to the best run as an artifact
joblib.dump(
    {"model": best["model"], "classes": list(iris.target_names), "version": f"{MODEL_NAME} v{version}"},
    "model.joblib",
)
with mlflow.start_run(run_id=best["run_id"]):
    mlflow.log_artifact("model.joblib")
print("saved model.joblib")
