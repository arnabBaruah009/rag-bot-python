from fastapi import Body, FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from crawler.crawl import crawl_website
from processing.chunk import split_documents
from vectorstore.store import create_vectorstore
from rag.chain import build_rag_chain

load_dotenv()

app = FastAPI(title="RAG API")

rag_chain = None  # global singleton


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    answer: str


class IngestRequest(BaseModel):
    url: str = "https://arnabbaruah009.github.io/arnabBaruah009/"


class IngestResponse(BaseModel):
    pages: int
    chunks: int
    status: str


@app.on_event("startup")
def startup_event():
    print("RAG API ready 🚀 (call POST /ingest to crawl and embed)")


@app.post("/ingest", response_model=IngestResponse)
def ingest(payload: IngestRequest = IngestRequest()):
    """
    Crawl the given URL, chunk documents, embed, and build the RAG chain.
    Call this before using /ask.
    """
    global rag_chain

    url = payload.url if payload else IngestRequest().url

    print("Crawling website...")
    documents = crawl_website(url)
    print(f"Crawled {len(documents)} pages")

    print("Splitting documents...")
    chunks = split_documents(documents)
    print(f"Created {len(chunks)} chunks")

    print("Creating vector store...")
    vectorstore = create_vectorstore(chunks)

    print("Building RAG chain...")
    rag_chain = build_rag_chain(vectorstore)

    return {
        "pages": len(documents),
        "chunks": len(chunks),
        "status": "ready",
    }


@app.post("/ask", response_model=AnswerResponse)
def ask_question(payload: QuestionRequest):
    if rag_chain is None:
        raise HTTPException(
            status_code=400,
            detail="RAG system not initialized. Call /ingest first."
        )

    result = rag_chain.invoke(payload.question)

    # If invoke() returns a dict, normalize it
    if isinstance(result, dict):
        result = result.get("answer", str(result))

    return {"answer": result}
