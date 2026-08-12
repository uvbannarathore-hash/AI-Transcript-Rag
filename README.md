# AI Audio/Video Transcription & RAG Agent

Upload an audio/video file (or paste a public YouTube URL), get a speaker-diarized,
timestamped transcript from **Google Gemini**, and immediately chat with that
transcript using a lightweight, **in-memory RAG** pipeline. Nothing is persisted —
delete the session and it's gone.

## Architecture

```
MP3 / WAV / MP4 / YouTube URL
            ↓
   Gemini File API / URL input
            ↓
 Gemini structured-output call  →  Transcript JSON (speakers, timestamps, text)
            ↓
   Chunk transcript + embed (text-embedding-004)   [in-memory only]
            ↓
      Session store (dict, keyed by session_id)
            ↓
   User question → embed → cosine similarity top-k → context
            ↓
     Gemini generateContent → grounded answer + timestamp/speaker sources
```

- **Backend**: FastAPI (`backend/`) — handles transcription, chunking/embedding, retrieval, and chat.
- **Frontend**: Streamlit (`frontend/app.py`) — upload UI, transcript viewer, chat UI, clear-session button.
- **Storage**: a single process-wide Python dict (`backend/session_store.py`). No database, no vector DB. Deleting a session or restarting the server wipes it completely.

## Project layout

```
ai-transcript-rag/
├── requirements.txt
├── .env.example
├── backend/
│   ├── config.py          # env vars, model names, chunk/top-k settings
│   ├── models.py           # Pydantic schemas (also used as Gemini response_schema)
│   ├── gemini_service.py   # all Gemini API calls (transcribe, embed, RAG answer)
│   ├── session_store.py    # in-memory session storage
│   ├── rag_service.py      # chunking + cosine-similarity retrieval
│   └── main.py              # FastAPI endpoints
└── frontend/
    └── app.py               # Streamlit UI
```

## Setup

```bash
cd ai-transcript-rag
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
cp .env.example .env
# edit .env and set GEMINI_API_KEY (get one at https://aistudio.google.com/apikey)
```

## Run

Start the backend:
```bash
uvicorn backend.main:app --reload --port 8000
```

Start the frontend (in a second terminal):
```bash
export BACKEND_URL=http://localhost:8000   # optional, this is the default
streamlit run frontend/app.py
```

Open the Streamlit URL it prints (usually `http://localhost:8501`).

## API endpoints (FastAPI, for direct/programmatic use)

| Method | Path | Description |
|---|---|---|
| `POST` | `/transcribe/file` | multipart upload (`file`) → `{session_id, transcript, source}` |
| `POST` | `/transcribe/youtube` | form field `youtube_url` → `{session_id, transcript, source}` |
| `POST` | `/chat` | `{session_id, question}` → `{answer, sources}` |
| `GET` | `/session/{id}` | session metadata |
| `GET` | `/session/{id}/transcript` | raw transcript JSON |
| `DELETE` | `/session/{id}` | wipes the session from memory (Clear Session) |

## Transcript JSON shape

```json
{
  "speakers": ["Yuvraj", "Nitish"],
  "language": "en",
  "segments": [
    {"speaker": "Yuvraj", "start_time": "00:02", "text": "Hello Nitish."},
    {"speaker": "Nitish", "start_time": "00:04", "text": "Hi, how are you?"}
  ]
}
```

Speaker names are only used when actually stated or clearly inferable in the
recording (enforced via the transcription prompt); otherwise segments are
labeled `Speaker 1`, `Speaker 2`, etc. — never invented.

**Chat missing answers that require connecting the dots (e.g. "who is X" when
X is only referenced indirectly).** Top-k similarity retrieval is a lossy
shortcut - it can retrieve the right chunk yet the model still fails to
connect a self-reference ("Speaker 2 explains they need proof that *Vijay
Singh* is alive" → Speaker 2 IS Vijay Singh) unless it's told to look for
that pattern. Two changes:
- For any transcript under `WHOLE_TRANSCRIPT_CHAR_LIMIT` (`config.py`,
  default 20,000 chars - comfortably covers a single call or meeting),
  regular Q&A now skips retrieval entirely and hands Gemini the **entire**
  transcript as context, so nothing can be missed by a bad similarity match.
  Retrieval is still used as a fallback for genuinely long transcripts, and
  separately to pick a small, relevant set of citations for the "Sources"
  section regardless of which context was used to answer.
- The RAG prompt (`RAG_SYSTEM_PROMPT` in `gemini_service.py`) now explicitly
  instructs the model to resolve third-person self-references and pronouns
  across excerpts before concluding something "isn't mentioned."

## How the RAG works (kept intentionally simple, no vector DB)

1. After transcription, consecutive segments are grouped into small windows
   (`CHUNK_WINDOW` in `config.py`, default 5 segments/chunk).
2. Each chunk is embedded once with Gemini's `text-embedding-004` and kept
   in memory alongside the session (`backend/session_store.py`).
3. On each question, the question is embedded and compared via cosine
   similarity against all chunks; the top-k (`TOP_K`, default 5) most
   relevant chunks are stuffed into the prompt as context.
4. Gemini is instructed to answer **only** from that context and to cite the
   speaker + timestamp for any fact it states, e.g. `(Nitish, 12:42)`.

## Extending it

The modules are intentionally decoupled so you can swap pieces later without
touching the rest:
- Swap `session_store.py` for Redis/SQLite if you later want persistence.
- Swap the cosine-similarity loop in `rag_service.py` for a real vector index
  (FAISS, Chroma, etc.) if transcripts get very long.
- `gemini_service.py` is the only file that talks to the Gemini SDK — model
  names/versions are all centralized in `config.py`.
