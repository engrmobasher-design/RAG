import hashlib
from pathlib import Path
from rag.parsers import extract
from rag.chunking import chunk_pages
from rag.embeddings import encode


def ingest(client, user_id, filename, data, opts):
    if len(data) > opts["max_mb"] * 1024 * 1024:
        raise ValueError(f"File exceeds {opts['max_mb']} MB limit.")
    digest = hashlib.sha256(data).hexdigest()
    existing = client.table("documents").select("id").eq("content_hash", digest).limit(1).execute().data
    if existing:
        return "Duplicate: this document is already in your knowledge base."
    pages = extract(filename, data)
    chunks = chunk_pages(pages, opts["chunk_words"], opts["overlap_words"])
    vectors = encode([c["content"] for c in chunks], opts["embedding"])
    # A unique per-user hash constraint protects against concurrent duplicate submissions.
    doc = client.table("documents").insert({"user_id": user_id, "filename": Path(filename).name[:255],
        "content_hash": digest, "chunk_count": 0, "status": "processing"}).execute().data[0]
    try:
        rows = [{**chunk, "user_id": user_id, "document_id": doc["id"],
                 "filename": doc["filename"], "embedding": vector}
                for chunk, vector in zip(chunks, vectors)]
        for start in range(0, len(rows), 40):
            client.table("document_chunks").insert(rows[start:start + 40]).execute()
        client.table("documents").update({"chunk_count": len(rows), "status": "ready"}).eq("id", doc["id"]).execute()
        return f"Processed {doc['filename']}: {len(rows)} chunks."
    except Exception:
        # Cascading delete rolls back partially inserted chunks.
        client.table("documents").delete().eq("id", doc["id"]).execute()
        raise


def documents(client):
    return client.table("documents").select("id,filename,chunk_count,status,created_at").order("created_at", desc=True).execute().data


def delete_document(client, document_id):
    client.table("documents").delete().eq("id", document_id).execute()
