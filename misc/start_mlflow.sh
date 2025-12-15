#!/bin/bash

# MLflow UI Startup Script
# This script starts MLflow UI as a service

# Set the project directory (adjust this path to your actual project location)
PROJECT_DIR="/opt/mlops-project"
VENV_DIR="${PROJECT_DIR}/mlflow_env"

# Use the full path to mlflow executable
MLFLOW_BIN="${VENV_DIR}/bin/mlflow"

# Check if mlflow exists
if [ ! -f "${MLFLOW_BIN}" ]; then
    echo "Error: mlflow not found at ${MLFLOW_BIN}"
    echo "Please ensure the virtual environment is set up correctly."
    exit 1
fi

# MLflow configuration
MLFLOW_BACKEND_STORE_URI="${MLFLOW_BACKEND_STORE_URI:-file:./mlruns}"
MLFLOW_DEFAULT_ARTIFACT_ROOT="${MLFLOW_DEFAULT_ARTIFACT_ROOT:-./mlruns}"

# Change to project directory
cd "${PROJECT_DIR}" || exit 1

# Start MLflow UI using full path
# Options:
# --host 0.0.0.0: Allow access from outside localhost
# --port 5000: Default MLflow port
# --backend-store-uri: Where to store MLflow data
"${MLFLOW_BIN}" ui \
    --host 0.0.0.0 \
    --port 5000 \
    --backend-store-uri "${MLFLOW_BACKEND_STORE_URI}" \
    --default-artifact-root "${MLFLOW_DEFAULT_ARTIFACT_ROOT}"

