def chunk_pages(pages, chunk_words=375, overlap_words=75):
    if chunk_words < 1 or overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size.")
    chunks = []
    for page_number, text in pages:
        words = text.split()
        step = chunk_words - overlap_words
        for start in range(0, len(words), step):
            part = words[start:start + chunk_words]
            if part:
                chunks.append({"page_number": page_number, "chunk_index": len(chunks) + 1,
                               "content": " ".join(part)})
            if start + chunk_words >= len(words):
                break
    return chunks
