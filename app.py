from fastapi import FastAPI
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


@app.on_event("startup")
def startup_event():
    """
    Runs once when the server starts
    """
    global rag_chain

    website_url = "https://arnabbaruah009.github.io/arnabBaruah009/"

    print("Crawling website...")
    documents = crawl_website(website_url)
    print(f"Crawled {len(documents)} pages")

    print("Splitting documents...")
    chunks = split_documents(documents)
    print(f"Created {len(chunks)} chunks")

    print("Creating vector store...")
    vectorstore = create_vectorstore(chunks)

    print("Building RAG chain...")
    rag_chain = build_rag_chain(vectorstore)

    print("RAG API ready 🚀")


@app.post("/ask", response_model=AnswerResponse)
def ask_question(payload: QuestionRequest):
    if rag_chain is None:
        return {"answer": "RAG system not initialized"}

    result = rag_chain.invoke(payload.question)

    # If invoke() returns a dict, normalize it
    if isinstance(result, dict):
        result = result.get("answer", str(result))

    return {"answer": result}
