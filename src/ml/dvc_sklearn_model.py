# import dvc.api as dvc
import warnings
# Suppress urllib3/OpenSSL compatibility warning (fixed by pinning urllib3<2.0)
warnings.filterwarnings("ignore", message=".*urllib3.*OpenSSL.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*NotOpenSSLWarning.*")

import mlflow 
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, f1_score
import os

# Set MLflow tracking URI if not set (for local development)
if not os.getenv("MLFLOW_TRACKING_URI"):
    os.environ["MLFLOW_TRACKING_URI"] = "file:./mlruns"

# Fetch dataset version from DVC
# dataset_path = "src/ml/data"
# dvc.get_url(dataset_path)

# Log dataset version in MLflow
# mlflow.log_artifact(dataset_path, artifact_path="datasets")

# Load dataset
data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
# pecision = precision_score(y_test, y_pred, average='weighted')
# f1 = f1_score(y_test, y_pred, average='weighted')

tags = {"team": "team-mlops",
        "dataset": "sklearn-iris", 
        "model": "random-forest"}
exp_name = "ml_sklearn_rf"

# Create or get experiment (handle if it already exists)
try:
    exp_id = mlflow.create_experiment(exp_name)
except Exception:
    # Experiment already exists, get its ID
    experiment = mlflow.get_experiment_by_name(exp_name)
    if experiment:
        exp_id = experiment.experiment_id
    else:
        print("Error creating or retrieving experiment.")
        raise

mlflow.set_experiment(experiment_name=exp_name)

# Log results in MLflow
with mlflow.start_run():
    mlflow.set_tags(tags)
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", accuracy)
#     mlflow.log_metric("precision", pecision)
#     mlflow.log_metric("f1_score", f1)
    # Use the new 'name' parameter instead of deprecated 'artifact_path'
    mlflow.sklearn.log_model(sk_model=model, name="random_forest_model")

    print(f"Model logged with accuracy: {accuracy}")
