import sys
import os
from pathlib import Path
from datetime import datetime

# Set tokenizers parallelism to avoid fork warnings (set early before any imports)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Add the script's directory to Python path to ensure imports work
script_dir = Path(__file__).parent.absolute()
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

# Import query_data components
from query_data import chain_options, chain_options_no_memory, load_vectorstore
import mlflow

# Configuration
EXPERIMENT_NAME = "docs-qa-chains"
CHAIN_TYPE = "basic"  # Options: "basic", "custom_prompt", "condense_prompt", "with_sources"
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
LLM_MODEL = "claude-sonnet-4-20250514"

# Set up MLflow experiment
try:
    experiment_id = mlflow.create_experiment(
        EXPERIMENT_NAME,
        tags={
            "project": "docs-qa",
            "domain": "rag",
            "framework": "langchain",
            "llm": "claude-sonnet-4"
        }
    )
    print(f"Created MLflow experiment: {EXPERIMENT_NAME}")
except Exception:
    # Experiment might already exist
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment:
        experiment_id = experiment.experiment_id
        print(f"Using existing MLflow experiment: {EXPERIMENT_NAME}")
    else:
        experiment_id = None
        print("Warning: Could not set up MLflow experiment")

# Set MLflow tracking URI (can be overridden by environment variable)
if not os.getenv("MLFLOW_TRACKING_URI"):
    mlflow.set_tracking_uri("http://localhost:5000")

mlflow.set_experiment(experiment_name=EXPERIMENT_NAME)

# Load vectorstore and create chain
print("Loading vectorstore...")
try:
    vectorstore = load_vectorstore()
    print("Vectorstore loaded successfully")
except FileNotFoundError as e:
    print(f"Error: {e}")
    print("Please run ingest_data.py first to create the vectorstore.")
    sys.exit(1)

print(f"Creating {CHAIN_TYPE} chain (without memory for MLflow logging)...")
# Use chain without memory for MLflow logging (memory cannot be saved)
chain = chain_options_no_memory[CHAIN_TYPE](tracer=None)
print("Chain created successfully (memory will be added at runtime when loading)")

# Log chain to MLflow
print("Logging chain to MLflow...")
with mlflow.start_run(experiment_id=experiment_id):
    # Set run tags
    mlflow.set_tag("chain_type", CHAIN_TYPE)
    mlflow.set_tag("llm_model", LLM_MODEL)
    mlflow.set_tag("embedding_model", EMBEDDING_MODEL)
    mlflow.set_tag("vectorstore_type", "FAISS")
    mlflow.set_tag("application", "docs-qa")
    mlflow.set_tag("purpose", "model_registry")
    
    # Set run parameters
    mlflow.log_param("chain_name", CHAIN_TYPE)
    mlflow.log_param("temperature", 0)
    mlflow.log_param("chunk_size", 600)
    mlflow.log_param("chunk_overlap", 100)
    mlflow.log_param("embedding_model_name", EMBEDDING_MODEL)
    mlflow.log_param("llm_model_name", LLM_MODEL)
    mlflow.log_param("has_memory", False)  # Memory removed for MLflow compatibility
    mlflow.set_tag("note", "Chain saved without memory - add ConversationBufferMemory at runtime")
    
    # Log the chain as a model
    # Note: FAISS vectorstores cannot be serialized directly by MLflow
    # Solution: Save chain configuration and vectorstore separately, then use pyfunc flavor
    try:
        import mlflow.pyfunc
        import json
        from query_data import create_chain_loader
        
        # Save chain configuration
        chain_config = {
            "chain_type": CHAIN_TYPE,
            "llm_model": LLM_MODEL,
            "embedding_model": EMBEDDING_MODEL,
            "vectorstore_path": "docs-vectorstore.pkl",
            "vectorstore_artifact_path": "vectorstore/docs-vectorstore.pkl"
        }
        config_path = script_dir / "chain_config.json"
        with open(config_path, "w") as f:
            json.dump(chain_config, f, indent=2)
        mlflow.log_artifact(str(config_path), artifact_path="rag_qa_chain")
        config_path.unlink()
        
        # Save the loader function code
        import inspect
        loader_code = inspect.getsource(create_chain_loader)
        # Also save a simple reconstruction script
        reconstruction_code = f'''"""
Reconstruction script for RAG chain from MLflow model.

Usage:
    import mlflow
    import pickle
    from pathlib import Path
    
    # Load the model
    model_uri = "path/to/model"
    chain = mlflow.pyfunc.load_model(model_uri)
    
    # Or reconstruct manually:
    from query_data import create_chain_loader
    loader_fn = create_chain_loader("{CHAIN_TYPE}", "path/to/docs-vectorstore.pkl")
    chain = loader_fn()
"""
from query_data import create_chain_loader

def load_chain_from_mlflow(model_uri, vectorstore_path):
    """Load chain from MLflow model URI."""
    loader_fn = create_chain_loader("{CHAIN_TYPE}", vectorstore_path)
    return loader_fn()
'''
        loader_path = script_dir / "reconstruct_chain.py"
        with open(loader_path, "w") as f:
            f.write(reconstruction_code)
        mlflow.log_artifact(str(loader_path), artifact_path="rag_qa_chain")
        loader_path.unlink()
        
        # Create a PyFunc model wrapper
        # Import prompts here to embed them in the class
        from query_data import QA_PROMPT, CONDENSE_QUESTION_PROMPT
        
        class RAGChainModel(mlflow.pyfunc.PythonModel):
            """PyFunc wrapper for RAG chain that loads vectorstore at runtime."""
            
            def __init__(self, chain_type, vectorstore_artifact_path, llm_model, qa_prompt, condense_prompt):
                self.chain_type = chain_type
                self.vectorstore_artifact_path = vectorstore_artifact_path
                self.llm_model = llm_model
                self.qa_prompt = qa_prompt
                self.condense_prompt = condense_prompt
                self._chain = None
            
            def load_context(self, context):
                """Load the vectorstore and create the chain."""
                import pickle
                from pathlib import Path
                from langchain.chains import ConversationalRetrievalChain
                from langchain_anthropic import ChatAnthropic
                
                # Load vectorstore from artifact path
                # Try multiple possible artifact paths
                vectorstore_file = None
                for possible_path in [self.vectorstore_artifact_path, "docs-vectorstore.pkl", "vectorstore/docs-vectorstore.pkl"]:
                    vectorstore_file = context.artifacts.get(possible_path)
                    if vectorstore_file:
                        break
                
                if not vectorstore_file:
                    available_artifacts = list(context.artifacts.keys()) if hasattr(context.artifacts, 'keys') else "unknown"
                    raise FileNotFoundError(
                        f"Vectorstore artifact not found. Tried: {self.vectorstore_artifact_path}, "
                        f"docs-vectorstore.pkl, vectorstore/docs-vectorstore.pkl. "
                        f"Available artifacts: {available_artifacts}"
                    )
                
                # Load vectorstore
                with open(vectorstore_file, "rb") as f:
                    vectorstore = pickle.load(f)
                
                retriever = vectorstore.as_retriever()
                llm = ChatAnthropic(model=self.llm_model, temperature=0)
                
                # Create chain based on type (inline logic to avoid query_data import)
                if self.chain_type == "basic":
                    self._chain = ConversationalRetrievalChain.from_llm(
                        llm=llm,
                        retriever=retriever
                    )
                elif self.chain_type == "custom_prompt":
                    self._chain = ConversationalRetrievalChain.from_llm(
                        llm=llm,
                        retriever=retriever,
                        combine_docs_chain_kwargs={"prompt": self.qa_prompt}
                    )
                elif self.chain_type == "condense_prompt":
                    self._chain = ConversationalRetrievalChain.from_llm(
                        llm=llm,
                        retriever=retriever,
                        condense_question_prompt=self.condense_prompt,
                        combine_docs_chain_kwargs={"prompt": self.qa_prompt}
                    )
                elif self.chain_type == "with_sources":
                    self._chain = ConversationalRetrievalChain.from_llm(
                        llm=llm,
                        retriever=retriever,
                        return_source_documents=True
                    )
                else:
                    raise ValueError(f"Unknown chain type: {self.chain_type}")
            
            def predict(self, context, model_input):
                """Run prediction on the chain."""
                if self._chain is None:
                    self.load_context(context)
                
                # Handle different input formats
                if isinstance(model_input, str):
                    question = model_input
                elif isinstance(model_input, dict):
                    question = model_input.get("question", model_input.get("input", ""))
                elif hasattr(model_input, "iloc"):
                    # Pandas DataFrame
                    question = model_input.iloc[0].get("question", model_input.iloc[0].get("input", ""))
                else:
                    question = str(model_input)
                
                result = self._chain.invoke({"question": question, "chat_history": []})
                return result.get("answer", str(result))
        
        # Ensure vectorstore exists before logging
        vectorstore_path = script_dir / "docs-vectorstore.pkl"
        if not vectorstore_path.exists():
            raise FileNotFoundError(f"Vectorstore not found at {vectorstore_path}")
        
        # Log as PyFunc model
        # The artifacts dictionary maps artifact paths to local file paths
        # Pass prompts and config to the model so it doesn't need to import query_data
        model_info = mlflow.pyfunc.log_model(
            artifact_path="rag_qa_chain",
            python_model=RAGChainModel(
                chain_type=CHAIN_TYPE,
                vectorstore_artifact_path="docs-vectorstore.pkl",
                llm_model=LLM_MODEL,
                qa_prompt=QA_PROMPT,
                condense_prompt=CONDENSE_QUESTION_PROMPT
            ),
            artifacts={"docs-vectorstore.pkl": str(vectorstore_path)},
            registered_model_name=f"docs-qa-{CHAIN_TYPE}",
        )
        print(f"Model logged successfully as PyFunc model!")
        print(f"Model URI: {model_info.model_uri}")
        
    except Exception as e:
        # Fallback: Save configuration and vectorstore as artifacts only
        print(f"Warning: Could not create PyFunc model ({e}), saving as artifacts only")
        import json
        
        chain_config = {
            "chain_type": CHAIN_TYPE,
            "llm_model": LLM_MODEL,
            "embedding_model": EMBEDDING_MODEL,
            "vectorstore_path": "docs-vectorstore.pkl",
            "note": "Load chain using: from query_data import create_chain_loader; loader_fn = create_chain_loader(chain_type, vectorstore_path); chain = loader_fn()"
        }
        config_path = script_dir / "chain_config.json"
        with open(config_path, "w") as f:
            json.dump(chain_config, f, indent=2)
        mlflow.log_artifact(str(config_path), artifact_path="rag_qa_chain")
        config_path.unlink()
        
        model_info = type('obj', (object,), {
            'model_uri': mlflow.active_run().info.artifact_uri + "/rag_qa_chain"
        })()
        print(f"Chain configuration logged as artifact at: {model_info.model_uri}")
        print("Note: Chain must be reconstructed manually using the configuration and vectorstore artifacts.")
        
        print(f"Run ID: {mlflow.active_run().info.run_id}")
        
        # Log vectorstore as artifact for reference
        vectorstore_path = script_dir / "docs-vectorstore.pkl"
        if vectorstore_path.exists():
            mlflow.log_artifact(str(vectorstore_path), artifact_path="vectorstore")
            print(f"Vectorstore artifact logged: {vectorstore_path}")
        
    except Exception as e:
        print(f"Error logging model to MLflow: {e}")
        import traceback
        traceback.print_exc()
        raise

print("MLflow logging complete!")
