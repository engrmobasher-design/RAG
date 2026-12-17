import os
import re
import hashlib
from typing import List, Dict, Tuple

import faiss
import fitz
import numpy as np
import streamlit as st
import tiktoken
from groq import Groq
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------
# Page configuration and visual design
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="DocuMind AI | Chat with your PDFs",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --ink: #17233d;
        --muted: #71809b;
        --blue: #5267f2;
        --violet: #8b5cf6;
        --teal: #12b8a6;
        --line: rgba(124, 142, 180, .20);
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(circle at 85% 2%, rgba(139,92,246,.10), transparent 27rem),
          radial-gradient(circle at 5% 22%, rgba(82,103,242,.08), transparent 25rem),
          #f7f8fd;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111b36 0%, #1b2850 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] * { color: #edf1ff; }
    [data-testid="stSidebar"] .stCaption { color: #b7c2e2 !important; }
    [data-testid="stSidebar"] input {
        background: rgba(255,255,255,.10) !important;
        color: white !important;
        border: 1px solid rgba(255,255,255,.18) !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: rgba(255,255,255,.10);
        border-color: rgba(255,255,255,.18);
    }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }
    .hero {
        padding: 1.7rem 1.8rem;
        border-radius: 24px;
        color: white;
        background: linear-gradient(115deg, #263d9c 0%, #5965e9 53%, #9461e8 100%);
        box-shadow: 0 16px 38px rgba(68,79,190,.20);
        position: relative;
        overflow: hidden;
        animation: rise .65s ease both;
        margin-bottom: 1.3rem;
    }
    .hero:after {
        content: "";
        position: absolute; width: 240px; height: 240px; border-radius: 50%;
        right: -60px; top: -110px;
        background: rgba(255,255,255,.10);
        box-shadow: -90px 160px 0 -45px rgba(255,255,255,.08);
    }
    .hero h1 {
        font-family: 'Manrope', sans-serif;
        font-size: clamp(1.8rem, 4vw, 2.65rem);
        font-weight: 800; letter-spacing: -1.3px; margin: 0 0 .35rem 0;
        color: white;
    }
    .hero p { margin: 0; color: rgba(255,255,255,.86); font-size: 1rem; }
    .eyebrow {
        font-size: .72rem; font-weight: 800; letter-spacing: 1.6px;
        text-transform: uppercase; color: #d9ddff; margin-bottom: .55rem;
    }
    .metric {
        background: rgba(255,255,255,.88); border: 1px solid var(--line);
        border-radius: 17px; padding: 1rem 1.1rem;
        box-shadow: 0 5px 20px rgba(35,49,91,.035);
        animation: rise .55s ease both;
    }
    .metric-label { color: var(--muted); font-size: .78rem; font-weight: 700; }
    .metric-value { color: var(--ink); font-size: 1.55rem; font-weight: 800; margin-top: .15rem; }
    .section-title {
        color: var(--ink); font-family: 'Manrope', sans-serif;
        font-size: 1.18rem; font-weight: 800; margin: 1.2rem 0 .7rem;
    }
    .soft-card {
        background: rgba(255,255,255,.88); border: 1px solid var(--line);
        border-radius: 18px; padding: 1rem 1.1rem;
        box-shadow: 0 6px 22px rgba(35,49,91,.04);
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 12px; border: 0; font-weight: 700;
        transition: transform .18s ease, box-shadow .18s ease;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(100deg, #5267f2, #875ce8);
        color: white; box-shadow: 0 7px 18px rgba(82,103,242,.20);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-2px); box-shadow: 0 9px 20px rgba(82,103,242,.16);
    }
    [data-testid="stChatMessage"] {
        background: rgba(255,255,255,.82);
        border: 1px solid var(--line); border-radius: 17px;
        padding: .85rem 1rem; margin-bottom: .7rem;
        animation: rise .35s ease both;
    }
    [data-testid="stFileUploader"] {
        background: rgba(255,255,255,.75);
        border: 1px dashed #aab5db; border-radius: 16px; padding: .5rem;
    }
    .source-pill {
        display: inline-block; padding: .28rem .6rem; margin: .2rem .25rem .2rem 0;
        border-radius: 8px; background: #eef0ff; color: #4656bf;
        font-size: .76rem; font-weight: 700;
    }
    .hint { color: #71809b; font-size: .86rem; }
    @keyframes rise { from { opacity: 0; transform: translateY(9px); } to { opacity: 1; transform: translateY(0); } }
    @media (max-width: 700px) {
        .block-container { padding: 1rem .8rem 2rem; }
        .hero { padding: 1.3rem; border-radius: 18px; }
        .hero p { font-size: .9rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Defaults and session state
# ---------------------------------------------------------------------
DEFAULT_MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_FILE_MB = 25

for key, default in {
    "faiss_index": None,
    "chunks": [],
    "embedding_model": None,
    "messages": [],
    "processed_fingerprint": None,
    "doc_names": [],
    "total_pages": 0,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------
# Cached model loading
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the embedding model (first run may take a minute)...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_resource
def get_tokenizer():
    # cl100k_base is a practical general-purpose tokenizer for chunk sizing.
    return tiktoken.get_encoding("cl100k_base")


# ---------------------------------------------------------------------
# PDF processing, chunking and indexing
# ---------------------------------------------------------------------
def extract_pdf_pages(uploaded_files) -> List[Dict]:
    pages = []
    for uploaded_file in uploaded_files:
        file_bytes = uploaded_file.getvalue()
        try:
            pdf = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise ValueError(f"Could not read {uploaded_file.name}: {exc}") from exc

        if pdf.is_encrypted:
            raise ValueError(f"{uploaded_file.name} is password-protected. Please upload an unlocked PDF.")

        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if text:
                pages.append({
                    "text": text,
                    "source": uploaded_file.name,
                    "page": page_number,
                })
        pdf.close()
    return pages


def chunk_pages(
    pages: List[Dict],
    chunk_size: int = 450,
    overlap: int = 75,
) -> List[Dict]:
    tokenizer = get_tokenizer()
    chunks = []
    step = max(1, chunk_size - overlap)

    for page in pages:
        token_ids = tokenizer.encode(page["text"])
        if not token_ids:
            continue

        for start in range(0, len(token_ids), step):
            token_slice = token_ids[start:start + chunk_size]
            if not token_slice:
                continue
            chunk_text = tokenizer.decode(token_slice).strip()
            if len(chunk_text) < 35:
                continue
            chunks.append({
                "text": chunk_text,
                "source": page["source"],
                "page": page["page"],
                "chunk_id": len(chunks) + 1,
            })
            if start + chunk_size >= len(token_ids):
                break
    return chunks


def build_faiss_index(chunks: List[Dict], model: SentenceTransformer):
    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    vectors = np.asarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve_chunks(question: str, top_k: int = 5) -> List[Tuple[Dict, float]]:
    model = st.session_state.embedding_model
    index = st.session_state.faiss_index
    chunks = st.session_state.chunks

    query_vector = model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    scores, indices = index.search(query_vector, min(top_k, len(chunks)))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            results.append((chunks[int(idx)], float(score)))
    return results


# ---------------------------------------------------------------------
# Groq answer generation
# ---------------------------------------------------------------------
def generate_answer(question: str, retrieved: List[Tuple[Dict, float]], api_key: str, model_name: str):
    client = Groq(api_key=api_key)

    context_parts = []
    for i, (chunk, score) in enumerate(retrieved, start=1):
        context_parts.append(
            f"[Source {i}: {chunk['source']}, page {chunk['page']}]\n{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    system_prompt = """You are DocuMind, a careful document question-answering assistant.
Answer the user's question using the supplied document context.
If the answer is not present in the context, clearly say that the uploaded documents do not contain enough information.
Do not invent facts, page numbers, quotations, or sources.
Be clear, helpful, and structured. Cite supporting sources inline using [Source 1], [Source 2], etc."""

    user_prompt = f"""DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

Answer only from the provided context and cite the relevant source labels."""

    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=1200,
    )
    return completion.choices[0].message.content or "The model returned an empty response."


# ---------------------------------------------------------------------
# Sidebar settings
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding:.5rem 0 1.1rem">
          <div style="font-size:1.8rem;font-weight:800;font-family:Manrope,sans-serif">
            <span style="color:#9daaff">✦</span> DocuMind AI
          </div>
          <div style="font-size:.78rem;color:#b7c2e2">YOUR PERSONAL KNOWLEDGE SPACE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### ⚙️ Model settings")
    secret_key = ""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_key = os.getenv("GROQ_API_KEY", "")

    api_key_input = st.text_input(
        "Groq API key",
        value="",
        type="password",
        placeholder="Enter your Groq API key",
        help="A key entered here is kept in this Streamlit session and is not saved to a file.",
    )
    api_key = api_key_input.strip() or secret_key

    model_name = st.text_input(
        "Groq model name",
        value=DEFAULT_MODEL,
        help="Enter a model ID currently available to your Groq account. Check Groq's model catalogue if this default is unavailable.",
    ).strip()

    st.caption("Get an API key at console.groq.com")
    st.markdown("---")
    st.markdown("### 🔎 Retrieval settings")
    top_k = st.slider("Number of context chunks", min_value=2, max_value=10, value=5)
    chunk_size = st.slider("Chunk size (tokens)", min_value=200, max_value=900, value=450, step=50)
    chunk_overlap = st.slider("Chunk overlap (tokens)", min_value=0, max_value=200, value=75, step=25)
    st.markdown("---")
    st.markdown("### 📌 Workspace")
    st.caption("Documents and the FAISS index are held in session memory. They are cleared when the session resets or the app restarts.")
    if st.button("Clear documents and chat", use_container_width=True):
        st.session_state.faiss_index = None
        st.session_state.chunks = []
        st.session_state.messages = []
        st.session_state.processed_fingerprint = None
        st.session_state.doc_names = []
        st.session_state.total_pages = 0
        st.rerun()


# ---------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">AI-POWERED DOCUMENT INTELLIGENCE</div>
      <h1>Chat with your knowledge.</h1>
      <p>Upload your PDFs, uncover insights, and get grounded answers in seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Metrics
metric_cols = st.columns(3)
metrics = [
    ("DOCUMENTS", str(len(st.session_state.doc_names))),
    ("TEXT CHUNKS", str(len(st.session_state.chunks))),
    ("PAGES INDEXED", str(st.session_state.total_pages)),
]
for col, (label, value) in zip(metric_cols, metrics):
    with col:
        st.markdown(
            f'<div class="metric"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown('<div class="section-title">1. Upload your documents</div>', unsafe_allow_html=True)
uploaded_files = st.file_uploader(
    "Choose PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
    help=f"Upload one or more PDFs. Maximum recommended size: {MAX_FILE_MB} MB per file.",
)

if uploaded_files:
    too_large = [f.name for f in uploaded_files if f.size > MAX_FILE_MB * 1024 * 1024]
    if too_large:
        st.error(f"These files exceed the {MAX_FILE_MB} MB per-file limit: {', '.join(too_large)}")
    else:
        current_fingerprint = hashlib.sha256(
            b"".join(f.name.encode("utf-8") + f.getvalue() for f in uploaded_files)
        ).hexdigest()

        if current_fingerprint != st.session_state.processed_fingerprint:
            if st.button("⚡ Process documents and build knowledge base", type="primary", use_container_width=True):
                try:
                    with st.status("Building your document knowledge base...", expanded=True) as status:
                        st.write("Extracting PDF text and page metadata...")
                        extracted_pages = extract_pdf_pages(uploaded_files)
                        if not extracted_pages:
                            raise ValueError(
                                "No selectable text was found. This may be a scanned PDF; OCR is not included in this starter version."
                            )

                        st.write(f"Extracted text from {len(extracted_pages)} pages.")
                        st.write("Splitting text into token-aware chunks...")
                        new_chunks = chunk_pages(extracted_pages, chunk_size, chunk_overlap)
                        if not new_chunks:
                            raise ValueError("No usable text chunks were created.")

                        st.write(f"Created {len(new_chunks)} chunks. Loading the embedding model...")
                        embedding_model = load_embedding_model()

                        st.write("Generating embeddings and creating the FAISS index...")
                        new_index = build_faiss_index(new_chunks, embedding_model)

                        st.session_state.embedding_model = embedding_model
                        st.session_state.faiss_index = new_index
                        st.session_state.chunks = new_chunks
                        st.session_state.doc_names = [f.name for f in uploaded_files]
                        st.session_state.total_pages = len(extracted_pages)
                        st.session_state.processed_fingerprint = current_fingerprint
                        st.session_state.messages = []
                        status.update(label="Your knowledge base is ready!", state="complete", expanded=False)
                    st.success("Documents processed successfully. You can now ask questions below.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Document processing failed: {exc}")
        else:
            st.success("These documents are already indexed in this session.")

if st.session_state.doc_names:
    st.markdown(
        '<div class="soft-card"><strong>Indexed documents</strong><br>'
        + "".join(
            f'<span class="source-pill">📄 {name}</span>'
            for name in st.session_state.doc_names
        )
        + "</div>",
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-title">2. Ask your documents</div>', unsafe_allow_html=True)

if st.session_state.faiss_index is None:
    st.info("Upload and process at least one PDF to activate document chat.")
else:
    if not api_key:
        st.warning("Add a Groq API key in the sidebar, or configure GROQ_API_KEY in Streamlit secrets.")
    if not model_name:
        st.warning("Enter a Groq model name in the sidebar.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("View retrieved sources"):
                    for source in message["sources"]:
                        st.markdown(
                            f"**{source['source']} — page {source['page']}** "
                            f"(similarity: {source['score']:.3f})"
                        )
                        st.caption(source["preview"])

    question = st.chat_input("Ask a question about your uploaded PDFs...")
    if question:
        if not api_key:
            st.error("Please enter your Groq API key in the sidebar before asking a question.")
        elif not model_name:
            st.error("Please enter a Groq model name in the sidebar.")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching your documents and preparing an answer..."):
                    try:
                        retrieved = retrieve_chunks(question, top_k=top_k)
                        answer = generate_answer(question, retrieved, api_key, model_name)
                        source_data = [
                            {
                                "source": chunk["source"],
                                "page": chunk["page"],
                                "score": score,
                                "preview": chunk["text"][:450] + ("..." if len(chunk["text"]) > 450 else ""),
                            }
                            for chunk, score in retrieved
                        ]
                        st.markdown(answer)
                        with st.expander("View retrieved sources"):
                            for source in source_data:
                                st.markdown(
                                    f"**{source['source']} — page {source['page']}** "
                                    f"(similarity: {source['score']:.3f})"
                                )
                                st.caption(source["preview"])

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": source_data,
                        })
                    except Exception as exc:
                        error_text = str(exc)
                        st.error(
                            "I couldn't complete the request. Check your Groq API key, model ID, "
                            f"network connection, and Groq account limits. Details: {error_text}"
                        )
                        # Keep the user's question in the visible history; errors are not stored as assistant answers.

st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#8792aa;font-size:.78rem;padding:.4rem">'
    'Built with Streamlit · FAISS · Sentence Transformers · Groq '
    '</div>',
    unsafe_allow_html=True,
)
