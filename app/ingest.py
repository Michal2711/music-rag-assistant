from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import glob
from retriever import get_vectorstore, get_embeddings
from config import settings
import fcntl
import time


def load_documents(data_dir: str = "../data/documents"):
    """Load PDF files from a directory using PyPDFLoader."""
    pdf_files = glob.glob(os.path.join(data_dir, "**/*.pdf"), recursive=True)
    if not pdf_files:
        raise ValueError(f"Folder {data_dir} is empty. Please add some PDF files to ingest.")

    all_documents = []
    for pdf_path in pdf_files:
        print(f"Loading: {pdf_path}")
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        all_documents.extend(docs)

    print(f"Loaded {len(all_documents)} pages from PDFs")
    return all_documents

def split_documents(documents):
    """Splits documents into smaller chunks"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,       # 500 characters
        chunk_overlap=settings.CHUNK_OVERLAP,  # 50 characters overlap
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks

def ingest(data_dir: str = "data/documents"):
    vectorstore = get_vectorstore()
    collection = vectorstore._collection
    
    lock_path = "/tmp/ingest.lock"
    
    with open(lock_path, "w") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            
            if collection.count() > 0:
                print(f"Database already contains {collection.count()} documents, skipping ingest.")
                return collection.count()
            
            collection.delete(where={"source": {"$ne": ""}})
            print("Database already cleared")
            
            documents = load_documents(data_dir)
            for doc in documents:
                doc.metadata["source"] = os.path.basename(doc.metadata["source"])
            
            chunks = split_documents(documents)
            
            print("Generating embeddings and saving to ChromaDB...")
            vectorstore.add_documents(chunks)
            
            count = collection.count()
            print(f"Completed! Documents in database: {count}")
            return count
            
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)

if __name__ == "__main__":
    files = glob.glob("../data/documents/**/*.pdf", recursive=True)
    print("Found PDF files:", files)
    ingest(data_dir="../data/documents")