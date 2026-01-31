# RAG Bot (Python)

Retrieval-Augmented Generation bot built in Python. Crawls a website, chunks the content, embeds it in a vector store (ChromaDB), and answers questions using a RAG chain (LangChain + Hugging Face).

## Requirements

- **Python** 3.10+
- **Dependencies** (see `requirements.txt`):
  - `langchain`, `langchain-community`, `langchain-huggingface`, `langchain-text-splitters`, `langchain-core`
  - `chromadb` (vector store)
  - `sentence-transformers` (embeddings)
  - `beautifulsoup4`, `requests` (crawling)
  - `python-dotenv`
- **Optional (for API mode):** `fastapi`, `uvicorn`

## Setup

1. **Clone the repo** (if applicable) and go to the project directory:

   ```bash
   cd rag-bot-python
   ```

2. **Create and activate a virtual environment:**

   ```bash
   python3.11 -m venv venv
   source venv/bin/activate   # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

   For **API mode**, also install:

   ```bash
   pip install fastapi uvicorn
   ```

4. **Environment variables** (optional):
   - Create a `.env` file in the project root.
   - For Hugging Face–backed models, set:
     ```bash
     HUGGINGFACEHUB_API_TOKEN=your_token_here
     ```

## How to Use

### Option 1: Web API (FastAPI)

1. **Start the server:**

   ```bash
   uvicorn app:app --reload
   ```

   The API will be available at `http://127.0.0.1:8000`. Docs: `http://127.0.0.1:8000/docs`.

2. **Ingest a website** (crawl, chunk, embed). Call once before asking questions:

   ```bash
   curl -X POST "http://127.0.0.1:8000/ingest" \
     -H "Content-Type: application/json" \
     -d '{"url": "https://example.com"}'
   ```

   Default URL if omitted: `https://arnabbaruah009.github.io/arnabBaruah009/`

3. **Ask a question:**
   ```bash
   curl -X POST "http://127.0.0.1:8000/ask" \
     -H "Content-Type: application/json" \
     -d '{"question": "Your question here"}'
   ```

### Option 2: CLI (interactive)

Run the script that crawls a fixed URL and then accepts questions in the terminal:

```bash
python -m api.main
```

Type your questions at the prompt; type `exit` to quit.

## Project structure

- `app.py` — FastAPI app with `/ingest` and `/ask` endpoints
- `api/main.py` — CLI entrypoint (crawl + interactive Q&A)
- `crawler/` — website crawling
- `processing/` — document chunking
- `vectorstore/` — ChromaDB vector store
- `rag/` — RAG chain and prompts
