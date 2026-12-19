import os
import streamlit as st


def setting(key, default=None):
    return st.secrets.get(key, os.environ.get(key, default))


def required():
    values = {key: setting(key) for key in ("SUPABASE_URL", "SUPABASE_KEY", "GROQ_API_KEY")}
    missing = [key for key, value in values.items() if not value]
    if missing:
        raise RuntimeError("Missing configuration: " + ", ".join(missing))
    return values


def options():
    return {
        "model": str(setting("LLM_MODEL", "llama-3.3-70b-versatile")),
        "embedding": str(setting("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")),
        "max_mb": int(setting("MAX_UPLOAD_MB", 10)),
        "chunk_words": int(setting("CHUNK_WORDS", 375)),
        "overlap_words": int(setting("OVERLAP_WORDS", 75)),
        "threshold": float(setting("SIMILARITY_THRESHOLD", 0.35)),
    }
