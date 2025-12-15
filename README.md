## mlops-projects
Database for the project is stored in `tools/mlflow/mlflow.db`
Artifacts are stored in `tools/mlflow/mlruns` and an S3 bucket

## Directories
- `kubeflow` is the striped down version of manifests (official kubeflow repository)
- `manifests` is the kubeflow repository
- `tools` contains different trials
- `tools/airflow` is the airflow installation
- `tools/mlflow` is the mlflow initial trial with `dvc` tool for data versioning.
- `tools/mlflow/autolog-test` is the experiment for autologging llm experiement runs
- `tools/mlflow/crawl4ai` is the tool for crawling data for AI tools especially LLMs
- `tools/mlflow/chat-your-data` is the github for RAG with OpenAI
- `tools/mlflow/dv-test` is the experiment trial for testing data versioning with dvc

## References
- airflow installation: https://airflow.atwish.org/docs/Installation/PiPy/
- airflow installation video: https://www.youtube.com/watch?v=JMHn1dxZuXM&t=74s
- mlflow installation: https://saturncloud.io/blog/getting-started-with-mlflow/
- mlflow installation and setup: https://www.youtube.com/watch?v=Az7Iv9DUdDw
- mlflow pipeline: https://www.youtube.com/watch?v=VC87yADNhIo&list=PLnAydDIKM5PnwTxgu9VRL2uy54uqDQhTk&index=7
- kubeflow installation: https://www.youtube.com/watch?v=QD6aZuUC0xE
- dvc installation: https://dev.to/aws-builders/ml-done-right-versioning-datasets-and-models-with-dvc-mlflow-4p3f
- create a logging model: https://docs.databricks.com/aws/en/mlflow/logged-model
- Track and compare logged models: https://docs.databricks.com/aws/en/mlflow/logged-model
- chat-your-data: https://github.com/hwchase17/chat-your-data
- nvidia- intro to LLM agents: https://developer.nvidia.com/blog/introduction-to-llm-agents/
- nvidia - building your first LLM agent: https://developer.nvidia.com/blog/building-your-first-llm-agent-application/
- nvidia blog - what is RAG: https://blogs.nvidia.com/blog/what-is-retrieval-augmented-generation/
- Langchain: https://docs.langchain.com/oss/python/langchain/quickstart
- Mlflow inference server: https://mlflow.org/docs/latest/ml/deployment/deploy-model-locally/
- tutorials: https://docs.databricks.com/aws/en/machine-learning/ai-ml-tutorials

## Steps Localhost
### Phase 1. MLOps: pipeline from local dev machine to remote ML tracking server
1. Test the ml code locally

2. Start a mlflow server (keep it running waiting for request from clients)
   cd ../tools/mlflow/
   source ./mlflow_env/bin/activate
   mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns

3. Mlflow tracking server is runnig at http://127.0.0.1:5000/

3. To deploy the ml code 
   MLFLOW_TRACKING_URI=http://localhost:5000 python3 ./src/ml/dvc_sklearn_model.py

4. Start another service for serving the model
    MLFLOW_TRACKING_URI=http://localhost:5000 mlflow models serve -m "models:/demo_model/Staging" -p 1234

5. Clients send requests to the server hosting the model and get predictions.
   curl http://127.0.0.1:1234/invocations -H "Content-Type:application/json"  --data '{"inputs": [[1, 2, 3, 4]]}'
  
  class 0 - 5.1,3.5,1.4,0.2
  class 1 - 7.0,3.2,4.7,1.4
  class 2 - 7.4,2.8,6.1,1.9

### Phase 2. Use internal data to develop AI model for internal use and host on ML server
1. Test locally
   MLFLOW_TRACKING_URI=http://localhost:5000 python3 ./src/rag/cli_app.py

2. Deploy the model in Mlflow

3. Serve the model for users
   MLFLOW_TRACKING_URI=http://localhost:5000 mlflow models serve -m "models:/trial-model/Staging" -p 1234 -h 0.0.0.0

4. Integrate with interactive UI for clients [Not Done]



### Steps for remote server
1. Test the ml code locally

2. Simulate a live Mlflow server. Login to AWS EC2 and start the service
   cd ~/Downloads
   ssh -i "<your-key>.pem" <user>@<server-host>
   cd mlflow
   pipenv shell
   
    > mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination s3://<your-artifact-bucket>

3. Go to browser
   http://<server-ip>:5000/

4. Create a PR or merge to main that triggers CI & CD pipeline
   - kicks off the workflow in `main.yml`

5. Confirms the deployment and release a model

6. Host the model and start serving it to client for prediction ()
   MLFLOW_TRACKING_URI=http://localhost:5000 mlflow models serve -m "models:/trial-model/Staging" -p 1234 -h 0.0.0.0

   If there is an error, run the following commands
    export PYENV_ROOT="$HOME/.pyenv"
    export PATH="$PYENV_ROOT/bin:$PATH"
    eval "$(pyenv init --path)"

7. Invoke from client,
    curl http://<server-ip>:1234/invocations -H "Content-Type:application/json"  --data '{"inputs": [[1, 2, 3, 4]]}'


   


MLFLOW_TRACKING_URI=http://localhost:5000 python3 ./src/rag/track_run.p


Invocation
- mlflow models serve -m ./mlruns/<experiment_id>/models/<model_id>/artifacts -p 1234

- mlflow models serve -m "models:/demo_model/Staging" -p 1234
  Example: MLFLOW_TRACKING_URI=http://localhost:5000 mlflow models serve -m "models:/demo_model/Staging" -p 1234


Testing
curl http://127.0.0.1:1234/invocations -H "Content-Type:application/json"  --data '{"inputs": [[1, 2, 3, 4]]}' 
{"predictions": [2]}%  


### Commands

- Server service 1:
ssh -i "<your-key>.pem" <user>@<server-host>

cd mlflow
pipenv shell
cd .. && ./start_mlflow.sh

mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination s3://<your-artifact-bucket>

http://<server-ip>:5000/

- Server service 2
MLFLOW_TRACKING_URI=http://localhost:5000 mlflow models serve -m "models:/trial-model/Staging" -p 1234 -h 0.0.0.0

MLFLOW_TRACKING_URI=http://localhost:5000 mlflow models serve -m "models:/docs-qa-basic/Staging" -p 3456 -h 0.0.0.0

export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init --path)"


--client
curl http://<server-ip>:1234/invocations -H "Content-Type:application/json"  --data '{"inputs": [[1, 2, 3, 4]]}'

