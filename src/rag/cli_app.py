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

# Import query_data - this will work from any directory
from query_data import chain_options, setup_mlflow_tracing
import mlflow
from rich.console import Console
from rich.prompt import Prompt


if __name__ == "__main__":
    c = Console()
    
    # Set up MLflow experiment
    experiment_name = "docs-qa-chains"
    try:
        experiment_id = mlflow.create_experiment(
            experiment_name,
            tags={
                "project": "docs-qa",
                "domain": "rag",
                "framework": "langchain",
                "llm": "claude-sonnet-4"
            }
        )
        c.print(f"[dim]Created MLflow experiment: {experiment_name}[/dim]")
    except Exception:
        # Experiment might already exist
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment:
            experiment_id = experiment.experiment_id
            c.print(f"[dim]Using existing MLflow experiment: {experiment_name}[/dim]")
        else:
            c.print("[yellow]Warning: Could not set up MLflow experiment, continuing without tracking[/yellow]")
            experiment_id = None
    
    try:
        model = Prompt.ask("Which QA model would you like to work with?",
                           choices=list(chain_options.keys()),
                           default="basic")
        
        # Set up MLflow run with properties and tags
        if experiment_id:
            mlflow_run = mlflow.start_run(experiment_id=experiment_id)
        else:
            mlflow_run = mlflow.start_run()
        
        try:
            # Set experiment tags (if experiment exists)
            if experiment_id:
                try:
                    mlflow.set_experiment_tag("model_type", model)
                    mlflow.set_experiment_tag("created_at", datetime.now().isoformat())
                    mlflow.set_experiment_tag("vectorstore", "docs-vectorstore.pkl")
                except Exception:
                    pass  # Tags might not be settable on experiment
            
            # Set run tags
            mlflow.set_tag("chain_type", model)
            mlflow.set_tag("llm_model", "claude-sonnet-4-20250514")
            mlflow.set_tag("embedding_model", "sentence-transformers/all-mpnet-base-v2")
            mlflow.set_tag("vectorstore_type", "FAISS")
            mlflow.set_tag("application", "docs-qa")
            
            # Set run properties (parameters)
            mlflow.log_param("chain_name", model)
            mlflow.log_param("temperature", 0)
            mlflow.log_param("chunk_size", 600)
            mlflow.log_param("chunk_overlap", 100)
            
            # Set up MLflow tracing (must be done after run is started)
            active_run = mlflow.active_run()
            if active_run:
                tracer = setup_mlflow_tracing(
                    experiment_name=experiment_name,
                    tags={
                        "chain_type": model,
                        "application": "docs-qa"
                    }
                )
                if tracer:
                    c.print(f"[green]MLflow tracking active - Run ID: {active_run.info.run_id}[/green]")
                    c.print(f"[dim]MLflow callback handler initialized[/dim]")
                else:
                    c.print(f"[yellow]Warning: MLflow run active but callback handler not created[/yellow]")
            else:
                c.print("[dim]MLflow tracking not active[/dim]")
                tracer = None
            
            chain = chain_options[model](tracer=tracer)
        except Exception as e:
            mlflow.end_run()
            raise
    except FileNotFoundError as e:
        c.print(f"[bold red]Error: {e}[/bold red]")
        c.print("[yellow]Please run ingest_data.py first to create the vectorstore.[/yellow]")
        sys.exit(1)
    except Exception as e:
        c.print(f"[bold red]Error initializing chain: {e}[/bold red]")
        sys.exit(1)

    c.print("[bold]Chat with your docs![/bold]")
    c.print("[bold red]---------------[/bold red]")
    c.print("[dim]Type 'exit' or 'quit' to end the conversation[/dim]")
    c.print("[bold red]---------------[/bold red]")

    try:
        while True:
            default_question = "How can I use this tool to help me with my project?"
            question = Prompt.ask("Your Question: ", default=default_question)
            
            if question.lower() in ['exit', 'quit', 'q']:
                c.print("[yellow]Goodbye![/yellow]")
                # End MLflow run if active
                if mlflow.active_run():
                    try:
                        mlflow.end_run()
                        c.print("[dim]MLflow run ended[/dim]")
                    except Exception:
                        pass
                break
            
            try:
                # Use invoke() instead of deprecated __call__()
                # Log the question as a parameter (if MLflow is active)
                if mlflow.active_run():
                    try:
                        mlflow.log_param("question", question)
                    except Exception:
                        pass
                
                result = chain.invoke({"question": question})
                
                # Log metrics (if MLflow is active)
                if mlflow.active_run():
                    try:
                        if result.get('answer'):
                            answer_length = len(result['answer'])
                            mlflow.log_metric("answer_length", answer_length)
                        
                        if model == "with_sources" and result.get('source_documents'):
                            num_sources = len(result['source_documents'])
                            mlflow.log_metric("num_source_documents", num_sources)
                        
                        # Log the answer as an artifact (text)
                        if result.get('answer'):
                            answer_file = script_dir / f"answer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                            with open(answer_file, "w") as f:
                                f.write(f"Question: {question}\n\n")
                                f.write(f"Answer: {result['answer']}\n")
                            mlflow.log_artifact(str(answer_file))
                            answer_file.unlink()  # Clean up temp file
                    except Exception:
                        pass  # Continue even if MLflow logging fails
                
                c.print("[green]Answer: [/green]" + result['answer'])

                # include a bit more if we're using `with_sources`
                if model == "with_sources" and result.get('source_documents', None):
                    c.print("[green]Sources: [/green]")
                    for doc in result['source_documents']:
                        c.print(f"[bold underline green]{doc.metadata.get('source', 'Unknown')}[/bold underline green]")
                        c.print("[green]" + doc.page_content[:200] + "..." if len(doc.page_content) > 200 else "[green]" + doc.page_content)
            except KeyboardInterrupt:
                c.print("\n[yellow]Interrupted by user. Goodbye![/yellow]")
                # End MLflow run if active
                if mlflow.active_run():
                    try:
                        mlflow.end_run()
                    except Exception:
                        pass
                break
            except Exception as e:
                c.print(f"[bold red]Error: {e}[/bold red]")
            
            c.print("[bold red]---------------[/bold red]")
    finally:
        # Ensure MLflow run is closed
        if mlflow.active_run():
            try:
                mlflow.end_run()
            except Exception:
                pass
