# from langchain_text_splitters import CharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredFileLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
import pickle
from pathlib import Path
import os

# Set tokenizers parallelism to avoid fork warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Get the directory where this script is located
script_dir = Path(__file__).parent
input_file = script_dir / "data.txt"
output_file = script_dir / "docs-vectorstore.pkl"

if not input_file.exists():
    raise FileNotFoundError(
        f"Input file not found at {input_file}. "
        "Please ensure state_of_the_union.txt exists in the src directory."
    )

print("Loading data...")
loader = UnstructuredFileLoader(str(input_file))
raw_documents = loader.load()

print("Splitting text...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100,
    length_function=len,
)
documents = text_splitter.split_documents(raw_documents)

print("Creating vectorstore...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
vectorstore = FAISS.from_documents(documents, embeddings)
with open(output_file, "wb") as f:
    pickle.dump(vectorstore, f)
print(f"Vectorstore saved to {output_file}")
