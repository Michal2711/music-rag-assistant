import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
from agent import get_agent
from ingest import ingest
import time
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import json

# Store the agent in memory (don't create a new one for each request)
llm_ready = False

@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm_ready
    print("Starting up...")
    
    try:
        print("Ingesting documents...")
        count = ingest(data_dir="data/documents")
        print(f"Ingested {count} chunks")
    except Exception as e:
        print(f"Ingest warning: {e}")
    
    llm_ready = True
    print("Ready!")
    yield

app = FastAPI(
    title="Music RAG Assistant",
    description="AI assistant for music research based on RAG architecture",
    version="1.0.0",
    lifespan=lifespan
)

# --- Request and Response Models ---

class QueryRequest(BaseModel):
    question: str
    selected_document: Optional[str] = None  # None means no specific document selected, use all available

class QueryResponse(BaseModel):
    answer: str
    processing_time_seconds: float

class IngestRequest(BaseModel):
    data_dir: str = "data/documents"

# --- Endpoints ---

@app.get("/health")
def health():
    return {"status": "ok", "agent_loaded": llm_ready}

@app.post("/ingest")
def ingest_documents(request: IngestRequest):
    """Load new documents into ChromaDB"""
    try:
        count = ingest(data_dir=request.data_dir)
        return {"message": f"Ingested successfully", "total_chunks": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Ask a question to the agent (no document filtering — use /query/stream instead)"""
    if not llm_ready:
        raise HTTPException(status_code=503, detail="Agent not loaded yet")
    
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        start = time.time()
        agent = get_agent()
        result = agent.invoke({
            "messages": [("human", request.question)]
        })
        elapsed = round(time.time() - start, 2)

        answer = result["messages"][-1].content
        return QueryResponse(answer=answer, processing_time_seconds=elapsed)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/query/stream")
async def query_stream(request: QueryRequest):
    agent = get_agent()

    question = request.question
    if request.selected_document:
        question = f"{request.question} Use only the {request.selected_document} document."

    async def generate():
        try:
            async for event in agent.astream_events(
                {"messages": [("human", question)]},
                version="v2"
            ):
                if event.get("event") == "on_chat_model_stream":
                    content = event["data"]["chunk"].content
                    if content:
                        yield f"data: {json.dumps(content)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps(f'Error: {str(e)}')}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")

@app.get("/debug")
def debug():
    from retriever import get_retriever
    retriever = get_retriever()
    docs = retriever.invoke("test")
    return {
        "docs_found": len(docs),
        "sample": docs[0].page_content[:200] if docs else "NO DOCUMENTS FOUND"
    }   

@app.get("/documents/stats")
def document_stats():
    from retriever import get_vectorstore
    vectorstore = get_vectorstore()
    data = vectorstore.get()
    
    counts: dict = {}
    for m in (data.get("metadatas") or []):
        source = m.get("source", "unknown").split("/")[-1].split("\\")[-1]
        counts[source] = counts.get(source, 0) + 1
    
    return {"chunks_per_document": counts}

@app.get("/documents")
def list_documents():
    try:
        from retriever import get_vectorstore
        vectorstore = get_vectorstore()
        data = vectorstore.get()
        sources = list(set(
            m.get("source", "unknown")
            for m in (data.get("metadatas") or [])
        ))
        filenames = [s.split("/")[-1].split("\\")[-1] for s in sources]
        return {
            "total_chunks": len(data.get("ids", [])),
            "total_documents": len(sources),
            "sources": filenames
        }
    except Exception as e:
        return {"total_chunks": 0, "total_documents": 0, "sources": [], "error": str(e)}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/", StaticFiles(directory="frontend", html=True), name="static")