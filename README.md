# HealthSense AI

HealthSense AI is a health information chatbot. The user describes symptoms in plain words. The app searches indexed health notes using embeddings, then a Groq model answers from the notes it found and shows the sources it used.

It gives general information only. It does not diagnose anyone.

## How it works

1. Source documents are split into small overlapping chunks. Sources are the health notes in `data/health_articles.json` plus medical books in `data/books`. Two open licensed OpenStax books are included, Pharmacology for Nurses as PDF and Anatomy and Physiology as text. Together with the notes they make more than 10,000 chunks. More books can be added as PDF, TXT or MD files. Book credits and licences are listed in `data/books/SOURCES.txt`.
2. Each chunk is converted into an embedding with a Hugging Face sentence transformer model and stored in Postgres with the pgvector extension, along with its title, source and page number.
3. When a user asks something, the question is embedded and pgvector returns the closest chunks by cosine similarity.
4. The chunks and the question go to a Groq model, which writes a short answer based only on those chunks. The response also names the model used and the sources, so it is always clear where an answer came from.

The LLM step is in `rag/llm.py`. It needs `GROQ_API_KEY` in the env file. Without a key, the app returns the closest note directly so it can still be tried locally, and the response says no model was used.

If no database url is configured, the app searches the bundled notes in memory instead. That makes it easy to try locally before setting up Postgres.

## Tech used

Python and Flask for the APIs and web page. Hugging Face sentence transformers for embeddings. Postgres with pgvector for semantic search. Groq for fast LLM inference.

## Setup

Create a virtual environment and install the packages.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Copy the example env file and fill in your own values.

```bash
cp .env.example .env
```

The env file needs these values.

`GROQ_API_KEY` is your Groq api key.
`GROQ_MODEL` is optional. It defaults to llama 3.1 8b instant.
`DATABASE_URL` is your Postgres connection string. Leave it empty to search the bundled notes in memory.

## Database setup

Start Postgres with pgvector using Docker.

```bash
docker run --name healthsense-db -e POSTGRES_PASSWORD=postgres -p 5432:5432 -d pgvector/pgvector:pg16
```

Set `DATABASE_URL` in `.env`, for example `postgresql://postgres:postgres@localhost:5432/postgres`, then load the notes.

```bash
python ingest.py
```

This creates the `health_documents` table, stores every chunk with its embedding and builds an HNSW index for fast search. Run it again after adding a book to `data/books` so the new chunks get indexed. Only add books you have the right to use.

## Run

```bash
python app.py
```

Open http://localhost:5000 in the browser.

For deployment, a Procfile is included for platforms that run gunicorn.

## API

`GET /health` returns the app status and how many documents are indexed.

`POST /chat` takes a JSON body with a `message` field. It returns the answer and the sources used.

```bash
curl -X POST http://localhost:5000/chat -H "Content-Type: application/json" -d "{\"message\": \"I have fever and body pain since yesterday\"}"
```

`POST /search` takes a `query` field and an optional `top_k` field. It returns the closest notes without calling the LLM. This is handy for checking retrieval quality on its own.

`GET /sources` returns how many documents are indexed.

## Project layout

`app.py` holds the Flask routes.
`ingest.py` loads notes into pgvector.
`rag/embeddings.py` creates embeddings with the Hugging Face model.
`rag/documents.py` loads notes and books and breaks them into chunks.
`rag/chunking.py` splits long text into overlapping chunks.
`rag/store.py` contains the pgvector store and the in memory store.
`rag/llm.py` builds the prompt and calls Groq.
`data/health_articles.json` contains the health notes.
`templates` and `static` contain the chat page.

## Tests

```bash
pytest
```

## Notes

The bundled notes are short general health summaries written for this project. For real use, replace them with reviewed medical sources and add a proper disclaimer flow.
