from langchain.chains import ConversationalRetrievalChain
from langchain_core.prompts import PromptTemplate
from langchain_anthropic import ChatAnthropic
import pickle
from pathlib import Path
import warnings

# Suppress LangChain deprecation warnings globally for ConversationBufferMemory
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*migrating_memory.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*ConversationBufferMemory.*")

from langchain.memory import ConversationBufferMemory
import os

# Set tokenizers parallelism to avoid fork warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Try to import MLflow tracing (optional)
try:
    from langchain_community.callbacks import MlflowCallbackHandler
    from langchain_core.callbacks import BaseCallbackHandler
    MLFLOW_AVAILABLE = True
    
    class SafeMlflowCallbackHandler(BaseCallbackHandler):
        """Wrapper around MlflowCallbackHandler that catches errors to prevent crashes.
        
        This wrapper ensures that callback errors don't crash the application,
        while still allowing successful traces to be recorded.
        """
        
        def __init__(self, mlflow_handler):
            super().__init__()
            self.mlflow_handler = mlflow_handler
            # Store the original handler for direct access if needed
            self._handler = mlflow_handler
        
        def __getattr__(self, name):
            # For callback methods, wrap them to catch errors
            if name.startswith('on_'):
                try:
                    original_method = getattr(self.mlflow_handler, name)
                    def safe_callback(*args, **kwargs):
                        try:
                            return original_method(*args, **kwargs)
                        except Exception as e:
                            # Silently catch errors - don't spam warnings
                            # The callback failed but we continue execution
                            return None
                    return safe_callback
                except AttributeError:
                    # Method doesn't exist, return no-op
                    return lambda *args, **kwargs: None
            else:
                # For non-callback attributes, delegate normally
                return getattr(self.mlflow_handler, name)
except ImportError:
    MLFLOW_AVAILABLE = False
    MlflowCallbackHandler = None
    BaseCallbackHandler = None
    SafeMlflowCallbackHandler = None

_template = """Given the following conversation and a follow up question, rephrase the follow up question to be a standalone question.
You can assume the question is about the documents in the knowledge base.

Chat History:
{chat_history}
Follow Up Input: {question}
Standalone question:"""
CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template(_template)

template = """You are an AI assistant for answering questions about the documents in the knowledge base.
You are given the following extracted parts of a long document and a question. Provide a conversational answer.
If you don't know the answer, just say "Hmm, I'm not sure." Don't try to make up an answer.
If the question is not about the knowledge base, politely inform them that you are tuned to only answer questions about these documents.
Lastly, answer the question as if you are a knowledgeable expert on the subject.
Question: {question}
=========
{context}
=========
Answer in Markdown:"""
QA_PROMPT = PromptTemplate(template=template, input_variables=[
                           "question", "context"])


def setup_mlflow_tracing(experiment_name=None, run_id=None, tags=None):
    """Set up MLflow tracing for LangChain chains.
    
    Args:
        experiment_name: Name of the MLflow experiment
        run_id: Optional MLflow run ID to use
        tags: Optional dictionary of tags for the run
    
    Returns:
        MlflowCallbackHandler instance or None if unavailable
    """
    if not MLFLOW_AVAILABLE:
        import warnings
        warnings.warn("MLflow callbacks not available - langchain_community not installed")
        return None
    try:
        import mlflow
        # Only create callback handler if MLflow has an active run
        active_run = mlflow.active_run()
        if active_run is None:
            import warnings
            warnings.warn("No active MLflow run - cannot create callback handler")
            return None
        
        # Ensure tags is a dictionary, not None
        handler_tags = tags if isinstance(tags, dict) else {}
        
        # Initialize callback handler WITHOUT run_id - let it auto-detect from active run
        # Passing run_id explicitly can cause initialization issues
        try:
            mlflow_handler = MlflowCallbackHandler(
                experiment=experiment_name or "langchain",
                tags=handler_tags
                # Note: Not passing run_id - let handler use active run automatically
            )
            
            # Verify the handler was created properly by checking mlflg exists
            if not hasattr(mlflow_handler, 'mlflg'):
                import warnings
                warnings.warn("MlflowCallbackHandler missing mlflg attribute")
                return None
            
            # Wrap in safe handler to catch errors but still allow successful traces
            # The safe wrapper will catch the AttributeError and allow execution to continue
            if SafeMlflowCallbackHandler:
                return SafeMlflowCallbackHandler(mlflow_handler)
            else:
                return mlflow_handler
        except Exception as init_error:
            import warnings
            import traceback
            warnings.warn(f"Failed to create MlflowCallbackHandler: {init_error}\n{traceback.format_exc()}")
            return None
    except Exception as e:
        import warnings
        import traceback
        warnings.warn(f"Could not initialize MLflow callback handler: {e}\n{traceback.format_exc()}")
        return None


def load_retriever():
    script_dir = Path(__file__).parent
    vectorstore_path = script_dir / "docs-vectorstore.pkl"
    
    if not vectorstore_path.exists():
        raise FileNotFoundError(
            f"Vectorstore file not found at {vectorstore_path}. "
            "Please run ingest_data.py first to create the vectorstore."
        )
    
    with open(vectorstore_path, "rb") as f:
        vectorstore = pickle.load(f)
    retriever = vectorstore.as_retriever()
    return retriever


def get_basic_qa_chain(tracer=None):
    llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0)
    retriever = load_retriever()
    with warnings.catch_warnings():
        # Suppress LangChain deprecation warnings for ConversationBufferMemory
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", message=".*migrating_memory.*")
        warnings.filterwarnings("ignore", message=".*ConversationBufferMemory.*")
        memory = ConversationBufferMemory(
            memory_key="chat_history", return_messages=True)
    # Ensure callbacks is a list if tracer is provided
    callbacks = [tracer] if tracer else []
    model = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        callbacks=callbacks)
    return model


def get_custom_prompt_qa_chain(tracer=None):
    llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0)
    retriever = load_retriever()
    with warnings.catch_warnings():
        # Suppress LangChain deprecation warnings for ConversationBufferMemory
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", message=".*migrating_memory.*")
        warnings.filterwarnings("ignore", message=".*ConversationBufferMemory.*")
        memory = ConversationBufferMemory(
            memory_key="chat_history", return_messages=True)
    # Ensure callbacks is a list if tracer is provided
    callbacks = [tracer] if tracer else []
    model = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        callbacks=callbacks)
    return model


def get_condense_prompt_qa_chain(tracer=None):
    llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0)
    retriever = load_retriever()
    with warnings.catch_warnings():
        # Suppress LangChain deprecation warnings for ConversationBufferMemory
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", message=".*migrating_memory.*")
        warnings.filterwarnings("ignore", message=".*ConversationBufferMemory.*")
        memory = ConversationBufferMemory(
            memory_key="chat_history", return_messages=True)
    # Ensure callbacks is a list if tracer is provided
    callbacks = [tracer] if tracer else []
    model = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        condense_question_prompt=CONDENSE_QUESTION_PROMPT,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
        callbacks=callbacks)
    return model


def get_qa_with_sources_chain(tracer=None):
    llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0)
    retriever = load_retriever()
    history = []
    # Ensure callbacks is a list if tracer is provided
    callbacks = [tracer] if tracer else []
    model = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        callbacks=callbacks)

    def model_func(question):
        new_input = {"question": question['question'], "chat_history": history}
        # Pass callbacks in config for each invocation
        config = {"callbacks": callbacks} if callbacks else {}
        result = model.invoke(new_input, config=config)
        history.append((question['question'], result['answer']))
        return result

    return model_func


chain_options = {
    "basic": get_basic_qa_chain,
    "with_sources": get_qa_with_sources_chain,
    "custom_prompt": get_custom_prompt_qa_chain,
    "condense_prompt": get_condense_prompt_qa_chain
}
