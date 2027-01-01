from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from retriever import get_retriever, source_metadata_filter
from tools import list_documents, summarize_document, compare_across_documents
from config import settings

@tool
def search_documents(query: str, source_filter: str = None) -> str:
    """Search for information in research documents about AI music generation,
    explainable AI for audio, generative models and symbolic music.
    Documents may be in Polish or English.
    
    Args:
        query: The search query
        source_filter: Optional filename to restrict search to one document
                       (e.g. 'Symbotunes.pdf' or 'SONICS.pdf')
    """
    filter_metadata = source_metadata_filter(source_filter) if source_filter else None
    retriever = get_retriever(filter_metadata=filter_metadata)
    docs = retriever.invoke(query)
    
    if not docs:
        return "No relevant information found."
    
    results = []
    for doc in docs:
        source = doc.metadata.get("source", "").split("\\")[-1].split("/")[-1]
        results.append(f"[Source: {source}]\n{doc.page_content}")
    
    return "\n\n---\n\n".join(results)

def get_agent():
    llm = ChatOpenAI(
        api_key=settings.OPENAI_API_KEY,
        model="gpt-4o-mini",
        temperature=0
    )

    agent = create_react_agent(
        model=llm,
        tools=[search_documents, list_documents, summarize_document, compare_across_documents],
        prompt=(
            "You are an expert AI research assistant specializing in music AI. "
            "You have access to multiple tools — choose the right one based on the question:\n"
            "- Use 'search_documents' for specific questions about music AI research.\n"
            "- Use 'list_documents' when asked what documents are available.\n"
            "- Use 'summarize_document' when asked to summarize a specific paper.\n"
            "- Use 'compare_across_documents' when asked to compare topics across papers.\n\n"
            "CRITICAL RULES:\n"
            "- Always cite which document each fact comes from.\n"
            "- NEVER mix information from different documents in a single answer.\n"
            "- If the question asks about a specific paper (e.g. 'Symbotunes'), "
            "use ONLY information from that paper's document.\n"
            "- If retrieved chunks contain information from multiple sources, "
            "clearly separate them and only use the relevant one.\n"
            "- When a question mentions a specific project or paper by name (e.g. 'Symbotunes project', "
            "'SONICS dataset'), ALWAYS use source_filter matching that document name.\n"
            "- 'Symbotunes project' → source_filter='Symbotunes.pdf'\n"
            "- 'SONICS dataset' or 'SpecTTTra' → source_filter='SONICS.pdf'\n"
        )
    )

    return agent