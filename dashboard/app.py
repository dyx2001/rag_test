"""RAG Dashboard — visualize ingestion chunks and query records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CHUNKS_DIR = _PROJECT_ROOT / "ingestion" / "data" / "chunks"
_QUERY_DIR = _PROJECT_ROOT / "query" / "data"

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Chunk APIs
# ---------------------------------------------------------------------------

def _load_chunk_file(path: Path) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


@app.route("/api/chunks/stats")
def chunk_stats():
    """Return per-file chunk counts and summary."""
    files: list[dict[str, Any]] = []
    total_chunks = 0
    for fpath in sorted(_CHUNKS_DIR.glob("*.jsonl")):
        chunks = _load_chunk_file(fpath)
        doc_id = fpath.stem
        sources = set(c.get("metadata", {}).get("source", "") for c in chunks)
        sections = set(c.get("metadata", {}).get("section", "") for c in chunks)
        files.append({
            "doc_id": doc_id,
            "file_name": fpath.name,
            "chunk_count": len(chunks),
            "sources": sorted(sources),
            "sections": sorted(s for s in sections if s),
        })
        total_chunks += len(chunks)

    return jsonify({
        "files": files,
        "total_files": len(files),
        "total_chunks": total_chunks,
        "avg_chunks_per_file": round(total_chunks / len(files), 1) if files else 0,
    })


@app.route("/api/chunks/<doc_id>")
def chunk_list(doc_id: str):
    """Return chunks for a file, with optional search and pagination."""
    fpath = _CHUNKS_DIR / f"{doc_id}.jsonl"
    if not fpath.exists():
        return jsonify({"error": "File not found"}), 404

    all_chunks = _load_chunk_file(fpath)

    # Search filter
    q = request.args.get("q", "").strip().lower()
    if q:
        filtered = []
        for c in all_chunks:
            content = c.get("content", "")
            meta = c.get("metadata", {})
            searchable = json.dumps({
                "content": content,
                "summary": meta.get("summary", ""),
                "keywords": meta.get("keywords", ""),
                "section": meta.get("section", ""),
                "context": meta.get("context", ""),
            }).lower()
            if q in searchable:
                # Highlight snippet around match
                idx = content.lower().find(q)
                snippet_start = max(0, idx - 60) if idx >= 0 else 0
                snippet = content[snippet_start:snippet_start + 200]
                filtered.append({
                    **c,
                    "_snippet": snippet,
                })
        all_chunks = filtered

    # Pagination
    page = max(1, int(request.args.get("page", "1")))
    per_page = min(100, max(5, int(request.args.get("per_page", "20"))))
    total = len(all_chunks)
    start = (page - 1) * per_page
    paged = all_chunks[start:start + per_page]

    return jsonify({
        "chunks": paged,
        "total": total,
        "page": page,
        "per_page": per_page,
        "total_pages": (total + per_page - 1) // per_page if total else 0,
        "doc_id": doc_id,
    })


@app.route("/api/chunks/<doc_id>/<chunk_id>")
def chunk_detail(doc_id: str, chunk_id: str):
    """Return a single chunk by id."""
    fpath = _CHUNKS_DIR / f"{doc_id}.jsonl"
    if not fpath.exists():
        return jsonify({"error": "File not found"}), 404

    for line in open(fpath, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        c = json.loads(line)
        if c.get("id", "").startswith(chunk_id):
            return jsonify(c)

    return jsonify({"error": "Chunk not found"}), 404


# ---------------------------------------------------------------------------
# Query APIs
# ---------------------------------------------------------------------------

@app.route("/api/queries")
def query_list():
    """Return all query records (summary only)."""
    records: list[dict[str, Any]] = []
    for fpath in sorted(_QUERY_DIR.glob("*.json"), reverse=True):
        with open(fpath, encoding="utf-8") as f:
            r = json.load(f)
        records.append({
            "query_id": r.get("query_id", fpath.stem),
            "query": r.get("query", ""),
            "query_rewrite": r.get("query_rewrite", ""),
            "multi_query": r.get("multi_query", []),
            "retrieval_count": len(r.get("retrieval_chunks", [])),
            "rerank_count": len(r.get("rerank_chunks", [])),
            "has_answer": bool(r.get("answer", "")),
            "timestamp": r.get("timestamp", ""),
            "elapsed_ms": r.get("elapsed_ms", 0),
        })

    return jsonify({"records": records, "total": len(records)})


@app.route("/api/queries/<query_id>")
def query_detail(query_id: str):
    """Return a full query record."""
    fpath = _QUERY_DIR / f"{query_id}.json"
    if not fpath.exists():
        return jsonify({"error": "Record not found"}), 404

    with open(fpath, encoding="utf-8") as f:
        return jsonify(json.load(f))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=9527, debug=True)
