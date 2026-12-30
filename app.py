"""HealthSense AI, a health information chatbot.

The user describes symptoms in plain words. The app searches indexed
health notes with embeddings, then asks a Groq model to answer from the
notes it found.
"""

import os

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from rag.embeddings import Embedder
from rag.llm import generate_answer
from rag.store import get_store

load_dotenv()

app = Flask(__name__)

_store = None


def get_app_store():
    # Built on first use so importing the app stays light.
    global _store
    if _store is None:
        _store = get_store(Embedder())
    return _store


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    try:
        documents = get_app_store().count()
    except Exception:
        documents = None
    return jsonify({"status": "ok", "documents_indexed": documents})


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "message is required"}), 400
    if len(message) > 1000:
        return jsonify({"error": "message is too long"}), 400

    documents = get_app_store().search(message, top_k=4)
    result = generate_answer(message, documents)
    sources = [
        {"title": doc["title"], "source": doc["source"],
         "page": doc.get("page"), "score": doc["score"]}
        for doc in documents
    ]
    return jsonify({"answer": result["answer"], "model": result["model"],
                    "sources": sources})


@app.route("/search", methods=["POST"])
def search():
    """Semantic search over the indexed notes, without the LLM step."""
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"error": "query is required"}), 400
    top_k = data.get("top_k", 3)
    try:
        top_k = max(1, min(int(top_k), 10))
    except (TypeError, ValueError):
        return jsonify({"error": "top_k must be a number"}), 400

    results = get_app_store().search(query, top_k=top_k)
    return jsonify({"query": query, "results": results})


@app.route("/sources")
def sources():
    try:
        count = get_app_store().count()
    except Exception:
        return jsonify({"error": "could not reach the document store"}), 503
    return jsonify({"documents_indexed": count})


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=os.getenv("FLASK_DEBUG") == "1")
