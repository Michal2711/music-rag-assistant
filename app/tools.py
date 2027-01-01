from langchain_core.tools import tool
from retriever import get_retriever, get_vectorstore, source_metadata_filter


@tool
def list_documents() -> str:
    """List all documents available in the knowledge base with their names."""
    try:
        vectorstore = get_vectorstore()
        data = vectorstore.get()
        sources = list(set(
            m.get("source", "unknown")
            for m in (data.get("metadatas") or [])
        ))
        filenames = [s.split("/")[-1].split("\\")[-1] for s in sources]
        return f"Available documents ({len(filenames)}): {', '.join(filenames)}"
    except Exception as e:
        return f"Error listing documents: {str(e)}"


@tool
def summarize_document(document_name: str) -> str:
    """
    Summarize the content of a specific document.
    Provide the exact filename, e.g. 'Symbotunes.pdf'.
    """
    try:
        filter_meta = source_metadata_filter(document_name)
        retriever = get_retriever(filter_metadata=filter_meta)
        chunks = retriever.invoke("summary overview introduction conclusion")
        if not chunks:
            return f"No content found for document: {document_name}"
        combined = "\n\n".join(chunk.page_content for chunk in chunks)
        return f"Content excerpts from {document_name}:\n\n{combined}"
    except Exception as e:
        return f"Error summarizing document: {str(e)}"


@tool
def compare_across_documents(query: str) -> str:
    """
    Search for a specific topic across ALL documents simultaneously,
    useful for comparing approaches described in different papers.
    Example query: 'GPT-2 architecture', 'training dataset', 'evaluation metrics'.
    """
    try:
        retriever = get_retriever(filter_metadata=None)
        chunks = retriever.invoke(query)
        if not chunks:
            return "No relevant content found across documents."
        by_source: dict = {}
        for chunk in chunks:
            source = chunk.metadata.get("source", "unknown").split("/")[-1]
            by_source.setdefault(source, []).append(chunk.page_content)
        result = ""
        for source, contents in by_source.items():
            result += f"\n--- {source} ---\n" + "\n".join(contents[:2])
        return result
    except Exception as e:
        return f"Error comparing documents: {str(e)}"