import streamlit as st
from rag.auth import login, register, current, logout
from rag.config import options, required
from rag.ingestion import ingest, documents, delete_document
from rag.chat import sessions, create_session, messages, save, title_from_question, delete_session
from rag.retrieval import retrieve
from rag.generation import answer

st.set_page_config(page_title="Document RAG Chatbot", page_icon="📚", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1150px; padding-top: 2rem}
[data-testid="stSidebar"] {background: color-mix(in srgb, var(--background-color) 94%, #4777c9)}
</style>""", unsafe_allow_html=True)
st.title("📚 Document RAG Chatbot")
st.caption("Private document knowledge base · Supabase + Groq + local embeddings")
try:
    required()
    opts = options()
except Exception as exc:
    st.error(str(exc))
    st.info("Configure .streamlit/secrets.toml or Streamlit Cloud secrets. See README.md.")
    st.stop()

client, user = current()
if not user:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Sign in")
        with st.form("login"):
            email = st.text_input("Email", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            submit = st.form_submit_button("Sign in", use_container_width=True)
        if submit:
            try:
                login(email, password)
                st.rerun()
            except Exception as exc:
                st.error(f"Sign in failed: {exc}")
    with right:
        st.subheader("Create account")
        with st.form("signup"):
            email = st.text_input("Email", key="signup_email")
            password = st.text_input("Password (at least 8 characters)", type="password", key="signup_password")
            submit = st.form_submit_button("Register", use_container_width=True)
        if submit:
            if len(password) < 8:
                st.error("Use a password of at least 8 characters.")
            else:
                try:
                    result = register(email, password)
                    st.success("Account created. Check your email for a confirmation link if required, then sign in.")
                except Exception as exc:
                    st.error(f"Registration failed: {exc}")
    st.stop()

with st.sidebar:
    st.header("My workspace")
    st.caption(user.email or "Signed in")
    if st.button("Log out", use_container_width=True):
        logout(client)
        st.rerun()
    st.divider()
    st.subheader("Upload documents")
    uploads = st.file_uploader("PDF, DOCX or TXT", type=["pdf", "docx", "txt"],
                               accept_multiple_files=True, help=f"Maximum {opts['max_mb']} MB per file")
    if st.button("Process documents", disabled=not uploads, use_container_width=True):
        for upload in uploads or []:
            try:
                with st.spinner(f"Processing {upload.name}..."):
                    outcome = ingest(client, user.id, upload.name, upload.getvalue(), opts)
                st.success(outcome)
            except Exception as exc:
                st.error(f"{upload.name}: {exc}")
        st.rerun()
    st.divider()
    st.subheader("My documents")
    try:
        docs = documents(client)
        st.metric("Documents", len(docs))
        st.metric("Chunks", sum(d["chunk_count"] for d in docs))
        for d in docs:
            with st.expander(f"📄 {d['filename']}"):
                st.caption(f"Status: {d['status']} | Chunks: {d['chunk_count']}")
                if st.button("Delete document", key=f"del_doc_{d['id']}"):
                    delete_document(client, d["id"])
                    st.rerun()
    except Exception as exc:
        st.error(f"Unable to load documents: {exc}")

st.subheader(f"Welcome, {(user.email or 'there').split('@')[0]}")
try:
    chats = sessions(client)
except Exception as exc:
    st.error(f"Unable to load conversations: {exc}")
    st.stop()

c1, c2, c3 = st.columns([4, 1, 1])
ids = [s["id"] for s in chats]
if st.session_state.get("active_chat") not in ids:
    st.session_state["active_chat"] = ids[0] if ids else None
with c1:
    if chats:
        selected = st.selectbox("Conversation", ids, index=ids.index(st.session_state["active_chat"]),
                                format_func=lambda sid: next(s["title"] for s in chats if s["id"] == sid))
        st.session_state["active_chat"] = selected
    else:
        st.info("Start a conversation to ask questions about your documents.")
with c2:
    st.write("")
    if st.button("＋ New", use_container_width=True):
        try:
            st.session_state["active_chat"] = create_session(client, user.id)["id"]
            st.rerun()
        except Exception as exc:
            st.error(str(exc))
with c3:
    st.write("")
    if st.button("Delete chat", disabled=not st.session_state["active_chat"], use_container_width=True):
        delete_session(client, st.session_state["active_chat"])
        st.session_state["active_chat"] = None
        st.rerun()

active = st.session_state["active_chat"]

def show_sources(sources):
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for s in sources:
                page = f" · PDF page {s['page_number']}" if s.get("page_number") else ""
                st.markdown(f"**[Source {s['source']}] {s['filename']}**{page} · Chunk {s['chunk_index']}")
                st.caption(s["content"])

if active:
    try:
        for m in messages(client, active):
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m["role"] == "assistant":
                    show_sources(m.get("sources") or [])
    except Exception as exc:
        st.error(f"Unable to load messages: {exc}")

question = st.chat_input("Ask a question about your uploaded documents...")
if question and question.strip():
    question = question.strip()[:4000]
    try:
        if not active:
            active = create_session(client, user.id)["id"]
            st.session_state["active_chat"] = active
        save(client, user.id, active, "user", question)
        title_from_question(client, active, question)
        with st.spinner("Searching documents and generating an answer..."):
            found = retrieve(client, question, opts)
            text, sources = answer(question, found, opts["model"])
        save(client, user.id, active, "assistant", text, sources)
        st.rerun()
    except Exception as exc:
        st.error(f"Unable to answer: {exc}")
