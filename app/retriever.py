from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer
import chromadb
from config import settings
from typing import List

class LocalEmbeddings(Embeddings):
    """Wrapper for local embeddings using SentenceTransformers."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()
    
    def embed_query(self, text: str) -> List[float]:
        return self.model.encode(text, normalize_embeddings=True).tolist()


def get_embeddings():
    if settings.EMBEDDING_MODEL == "openai":
        return OpenAIEmbeddings(
            api_key=settings.OPENAI_API_KEY,
            model="text-embedding-3-small"
        )
    elif settings.EMBEDDING_MODEL == "huggingface":
        return LocalEmbeddings("all-MiniLM-L6-v2")
    else:
        raise ValueError("Invalid embedding model specified")


def get_vectorstore() -> Chroma:
    client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
    return Chroma(
        client=client,
        collection_name=settings.COLLECTION_NAME,
        embedding_function=get_embeddings()
    )

def source_metadata_filter(document_name: str) -> dict:
    """Chroma filter for one document. Ingest stores the bare file name as `source`."""
    name = document_name.replace("\\", "/").split("/")[-1].strip()
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return {"source": name}


def get_retriever(filter_metadata: dict = None):
    vectorstore = get_vectorstore()
    search_kwargs = {"k": 8, "fetch_k": 30}
    if filter_metadata:
        search_kwargs["filter"] = filter_metadata
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs
    )