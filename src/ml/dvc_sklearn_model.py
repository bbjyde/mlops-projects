# import dvc.api as dvc
import mlflow 
import mlflow.sklearn as mlflow_sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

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

tags = {"team": "team-mlops",
        "dataset": "sklearn-iris", 
        "model": "random-forest"}
exp_name = "ml_sklearn_rf"
exp_id = mlflow.create_experiment(exp_name)
mlflow.set_experiment(experiment_name=exp_name)

# Log results in MLflow
with mlflow.start_run(nested=True):
    mlflow.set_tags(tags)
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", accuracy)
    mlflow_sklearn.log_model(model, "random_forest_model")

    print(f"Model logged with accuracy: {accuracy}")
