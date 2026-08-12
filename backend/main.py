import mimetypes
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware

from backend import config, gemini_service, rag_service
from backend.models import (
    ActionItemsResponse,
    ChatRequest,
    ChatResponse,
    SessionInfo,
    SourceRef,
    SummaryResponse,
    TranscribeResponse,
)
from backend.session_store import store

# Bump this string every time gemini_service.py's prompts change, and check it
# via GET /health after restarting - if it doesn't match what you expect, the
# running server is NOT using your latest files (old process still running,
# wrong file path, Docker image not rebuilt, etc.) and no prompt fix will show
# up in the UI until that's resolved.
BUILD_MARKER = "self-review-v3-2026-08-12"

app = FastAPI(title="AI Transcript & RAG Agent", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "build": BUILD_MARKER}


@app.post("/transcribe/file", response_model=TranscribeResponse)
async def transcribe_file(file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower()
    if ext not in config.ALLOWED_AUDIO_VIDEO_EXT:
        raise HTTPException(
            400,
            f"Unsupported file type '{ext}'. Allowed: {sorted(config.ALLOWED_AUDIO_VIDEO_EXT)}",
        )

    mime_type = mimetypes.guess_type(file.filename)[0] or "application/octet-stream"

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        transcript = gemini_service.transcribe_local_file(tmp_path, mime_type)
        chunks = rag_service.build_chunks(transcript)
        session_id = store.create(source=file.filename, transcript=transcript, chunks=chunks)

        return TranscribeResponse(session_id=session_id, transcript=transcript, source=file.filename)

    except Exception as e:
        raise HTTPException(500, f"Transcription failed: {e}")
    finally:
        # Never persist the uploaded media - delete the temp copy immediately.
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/transcribe/youtube", response_model=TranscribeResponse)
async def transcribe_youtube(youtube_url: str = Form(...)):
    if "youtube.com" not in youtube_url and "youtu.be" not in youtube_url:
        raise HTTPException(400, "Please provide a valid public YouTube URL.")

    try:
        transcript = gemini_service.transcribe_youtube_url(youtube_url)
        chunks = rag_service.build_chunks(transcript)
        session_id = store.create(source=youtube_url, transcript=transcript, chunks=chunks)
        return TranscribeResponse(session_id=session_id, transcript=transcript, source=youtube_url)
    except Exception as e:
        raise HTTPException(500, f"Transcription failed: {e}")


def _detect_intent(question: str) -> str:
    """Global questions (summary/action items) need the WHOLE transcript, not
    top-k similar snippets, or they come out incomplete/wrong. Route those to
    dedicated full-transcript generators instead of embedding retrieval."""
    q = question.lower()
    if any(kw in q for kw in config.SUMMARY_INTENT_KEYWORDS):
        return "summary"
    if any(kw in q for kw in config.ACTION_ITEM_INTENT_KEYWORDS):
        return "action_items"
    return "qa"


def _format_summary_answer(summary) -> str:
    lines = [summary.overview, "", "**Key points:**"]
    lines += [f"- {p}" for p in summary.key_points]
    if summary.decisions:
        lines += ["", "**Decisions:**"]
        lines += [f"- {d}" for d in summary.decisions]
    return "\n".join(lines)


def _format_action_items_answer(result) -> str:
    if not result.action_items:
        return "No clear action items were mentioned in this transcript."
    lines = []
    for item in result.action_items:
        owner = f" — owner: {item.owner}" if item.owner else ""
        lines.append(f"- **{item.description}**{owner} (raised by {item.raised_by}, {item.timestamp})")
    return "\n".join(lines)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    session = store.get(req.session_id)
    if session is None:
        raise HTTPException(404, "Session not found or has expired. Please re-transcribe.")

    if not session.transcript.segments:
        return ChatResponse(answer="The transcript is empty, so there's nothing to answer from.", sources=[])

    intent = _detect_intent(req.question)

    if intent == "summary":
        if session.summary is None:
            session.summary = gemini_service.generate_summary(session.transcript)
        return ChatResponse(answer=_format_summary_answer(session.summary), sources=[])

    if intent == "action_items":
        if session.action_items is None:
            session.action_items = gemini_service.extract_action_items(session.transcript)
        sources = [
            SourceRef(speaker=i.raised_by, start_time=i.timestamp, text=i.description)
            for i in session.action_items.action_items
        ]
        return ChatResponse(answer=_format_action_items_answer(session.action_items), sources=sources)

    # Default: targeted question. For short/medium transcripts, hand Gemini
    # the WHOLE transcript rather than a lossy top-k similarity subset - this
    # is what a "who is X" question needs when the clue is an indirect
    # self-reference elsewhere in the conversation. Retrieval is still used
    # to pick a small, relevant set of citations to show under "Sources".
    transcript_char_count = sum(len(s.text) for s in session.transcript.segments)
    use_full_transcript = transcript_char_count <= config.WHOLE_TRANSCRIPT_CHAR_LIMIT

    if use_full_transcript:
        context_items = gemini_service.full_transcript_context_items(session.transcript)
    else:
        context_items = [
            {"speaker": c.speaker, "start_time": c.start_time, "end_time": c.end_time, "text": c.text}
            for c in rag_service.retrieve(req.question, session.chunks)
        ]
        if not context_items:
            return ChatResponse(answer="The transcript is empty, so there's nothing to answer from.", sources=[])

    answer = gemini_service.generate_rag_answer(req.question, context_items)

    # Sources shown to the user: always the top few most relevant chunks,
    # regardless of whether the full transcript or retrieval was used to
    # actually generate the answer above.
    cited_chunks = rag_service.retrieve(req.question, session.chunks, top_k=5) if session.chunks else []
    sources = [
        SourceRef(speaker=c.speaker, start_time=c.start_time, text=c.text[:200])
        for c in cited_chunks
    ]
    return ChatResponse(answer=answer, sources=sources)


@app.get("/session/{session_id}/summary", response_model=SummaryResponse)
def get_summary(session_id: str):
    session = store.get(session_id)
    if session is None:
        raise HTTPException(404, "Session not found or has expired.")
    if session.summary is None:
        session.summary = gemini_service.generate_summary(session.transcript)
    return SummaryResponse(summary=session.summary)


@app.get("/session/{session_id}/action-items", response_model=ActionItemsResponse)
def get_action_items(session_id: str):
    session = store.get(session_id)
    if session is None:
        raise HTTPException(404, "Session not found or has expired.")
    if session.action_items is None:
        session.action_items = gemini_service.extract_action_items(session.transcript)
    return ActionItemsResponse(result=session.action_items)


@app.get("/session/{session_id}", response_model=SessionInfo)
def get_session(session_id: str):
    session = store.get(session_id)
    if session is None:
        raise HTTPException(404, "Session not found or has expired.")
    return SessionInfo(
        session_id=session.session_id,
        source=session.source,
        num_segments=len(session.transcript.segments),
        created_at=session.created_at,
    )


@app.get("/session/{session_id}/transcript")
def get_transcript(session_id: str):
    session = store.get(session_id)
    if session is None:
        raise HTTPException(404, "Session not found or has expired.")
    return session.transcript.model_dump()


@app.delete("/session/{session_id}")
def delete_session(session_id: str):
    """Explicit 'Delete Transcript / Clear Session' action - wipes everything in memory."""
    deleted = store.delete(session_id)
    if not deleted:
        raise HTTPException(404, "Session not found (may have already expired).")
    return {"status": "deleted", "session_id": session_id}