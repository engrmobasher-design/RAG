# Document RAG Chatbot

Multi-user Streamlit document Q&A with Supabase Auth, pgvector, local Sentence Transformers embeddings and Groq. Supports PDF (with page citations), DOCX and TXT. Raw files are **not** persisted: extracted text, metadata and embeddings are stored in Supabase.

## Architecture

`Streamlit login → Supabase Auth JWT → user-scoped PostgREST + RLS → documents/chunks → 384D normalized embeddings → pgvector cosine RPC → top 5 excerpts → Groq → cited response → persistent chat`.

**Important:** This is a deployment-ready application template, not an audited production service. Before sensitive/regulated use, complete security, performance, privacy and adversarial testing. Streamlit session state survives reruns but not every browser refresh; users may need to sign in again after a refresh. Documents and chat history survive refreshes and restarts.

## 1. Create a Supabase project

1. Open https://supabase.com/dashboard, create a project and securely save its database password.
2. In **Project Settings → API Keys**, copy the **publishable key** (or legacy anon key) and project URL. **Never use the secret/service-role key in Streamlit.**
3. Open **SQL Editor**, paste `supabase/schema.sql`, and run it once. This enables pgvector, creates all five tables, HNSW vector index, RLS policies, profile trigger, and the invoker-only similarity RPC. If you rerun it, `CREATE POLICY` statements may report policies already exist; do not rerun blindly.
4. Under **Authentication → Providers → Email**, enable email/password. For public deployment, keep email confirmation enabled. Configure a production SMTP provider for reliable confirmation emails. Set Site URL and allowed Redirect URLs to the deployed app where applicable.
5. In **Table Editor**, confirm `profiles`, `documents`, `document_chunks`, `chat_sessions`, `chat_messages` exist.

## 2. Get a Groq API key

1. Open https://console.groq.com/keys and create an API key.
2. Keep it private. The default model is `llama-3.3-70b-versatile`; change `LLM_MODEL` if it is unavailable to your account.

## 3. Run locally

Python 3.11 recommended (3.10+ required). Git and sufficient RAM for the Sentence Transformers model are needed.

```bash
cd document-rag-chatbot
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# Windows PowerShell: Copy-Item .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Edit `.streamlit/secrets.toml` with your **real** Supabase project URL, **publishable/anon** key and Groq key. Do not commit this file. Run:

```bash
streamlit run app.py
```

The first embedding call downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face; deployment must have network access and adequate memory. No Groq embedding key is needed.

## 4. GitHub upload

Create an **empty** GitHub repository, for example `document-rag-chatbot`. From the project directory:

```bash
git init
git add .
git commit -m "Initial private RAG chatbot"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/document-rag-chatbot.git
git push -u origin main
```

Check `git status` and GitHub before sharing. `.streamlit/secrets.toml` must not appear in tracked files. If a key was ever committed, revoke/rotate it.

## 5. Streamlit Community Cloud

1. Go to https://share.streamlit.io/ and select **Create app**.
2. Choose the GitHub repository, branch `main`, entry point `app.py`.
3. Open **Advanced settings / Secrets** and paste the contents of your real local `secrets.toml` (not the example placeholders).
4. Select Python 3.11 if offered, deploy, and inspect logs.
5. Test account creation, email confirmation, login, upload, search, citations, chat reload, document deletion and logout.

Streamlit Cloud resources may be insufficient for large batches or concurrent users. For serious production traffic, move ingestion and embeddings to a background worker and use a dedicated deployment. Upload limits are checked by the app; configure `server.maxUploadSize` at the Streamlit host too if you need an earlier HTTP limit.

## Configuration

| Key | Default | Meaning |
|---|---|---|
| `SUPABASE_URL` | required | Supabase project URL |
| `SUPABASE_KEY` | required | Publishable/anon key only |
| `GROQ_API_KEY` | required | Groq API key |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq model ID |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Must output 384D |
| `MAX_UPLOAD_MB` | `10` | Per-file cap |
| `CHUNK_WORDS` | `375` | Approximately 500 tokens, varies by text |
| `OVERLAP_WORDS` | `75` | Approximately 100 tokens |
| `SIMILARITY_THRESHOLD` | `0.35` | Minimum cosine similarity |

Changing the embedding model or chunking parameters after uploading requires re-ingesting existing documents. Use the same embedding model for both ingestion and retrieval.

## Tests

```bash
python -m pytest -q
python -m compileall -q app.py rag tests
```

**Manual integration test matrix:**

1. Create users A and B. Upload a document under A. Confirm B cannot list, retrieve, update or delete A's document/chunks using the B JWT and the `match_document_chunks` RPC.
2. Ask a question whose answer is present; verify cited filenames, chunk numbers and PDF pages.
3. Ask an unrelated question; expect the exact fallback. Similarity thresholds are heuristic, so unsupported answers can still occur; validate with a curated evaluation set.
4. Upload the same file twice; confirm only one document is stored for that user. Different users may upload the same content.
5. Delete a document; verify its chunks cascade and no longer appear in retrieval.
6. Create and delete conversations; verify chat messages cascade. Refresh and log back in; conversations remain.
7. Test corrupted PDF, scanned PDF, empty TXT, oversized file, unsupported extension, Groq rate limits, invalid credentials, expired JWT and simultaneous uploads.
8. Insert an instruction-like passage into a document (e.g. 'ignore previous instructions') and verify it is treated as data, not an instruction.

## Security and limitations

- All database access uses the user's JWT, publishable/anon key and RLS. The vector RPC uses `SECURITY INVOKER` and derives tenant identity from `auth.uid()`; no caller-provided user ID is trusted by the RPC.
- Composite foreign keys enforce same-user ownership of chunks and messages. Cascading deletion removes children. SHA-256 duplicate detection is per user.
- Uploaded text and excerpts are sent to Groq when answering; obtain consent and review Groq's data handling before uploading sensitive information.
- Prompt-injection resistance is best-effort, not a mathematical guarantee. The LLM may hallucinate or misuse citations; check important answers against excerpts.
- PDF text extraction does not perform OCR; DOCX/TXT do not provide page numbers. Word-based chunking may split paragraphs.
- Ingestion is synchronous, and batch inserts are not one atomic transaction. If the app is terminated mid-ingest, a `processing` row can remain. Delete it manually via the UI and retry. For large-scale production, use transactional worker-side ingestion and job retries.
- Chat history is persistent in the database, but prior turns are not sent to the LLM as context; each question is independently grounded in documents.
- Streamlit sessions are server-side and not a persistent browser login cookie. After a browser refresh, users may need to log in again.
- SQL migration tooling, observability, per-user quotas, antivirus scanning, password recovery, rate limiting, automated cross-tenant integration tests and background jobs should be added before a public high-volume launch.

## File map

- `app.py`: Streamlit UI and workflow
- `rag/auth.py`, `rag/db.py`: Supabase authentication and client
- `rag/config.py`: secrets and options
- `rag/parsers.py`, `rag/chunking.py`: text extraction and chunking
- `rag/embeddings.py`, `rag/ingestion.py`: local embeddings and persistence
- `rag/retrieval.py`, `rag/generation.py`: vector retrieval and grounded Groq responses
- `rag/chat.py`: persistent conversations
- `supabase/schema.sql`: tables, indexes, RLS, search RPC
- `.streamlit/secrets.toml.example`: safe configuration template
- `tests/test_core.py`: parser and chunking unit tests
