import streamlit as st
from sentence_transformers import SentenceTransformer


@st.cache_resource(show_spinner="Loading local embedding model...")
def model(name):
    return SentenceTransformer(name)


def encode(texts, model_name, batch_size=32):
    vectors = model(model_name).encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                        show_progress_bar=False)
    if any(len(v) != 384 for v in vectors):
        raise ValueError("Embedding model must return 384-dimensional vectors.")
    return [v.tolist() for v in vectors]
