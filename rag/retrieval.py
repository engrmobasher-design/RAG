from rag.embeddings import encode


def retrieve(client, question, opts, limit=5):
    vector = encode([question], opts["embedding"])[0]
    result = client.rpc("match_document_chunks", {"query_embedding": vector,
        "match_threshold": opts["threshold"], "match_count": limit}).execute()
    return result.data or []
