"""
Pure in-memory storage for transcripts + their RAG chunk embeddings.

Nothing here ever touches disk or a database. Everything lives in a plain
Python dict for the lifetime of the server process, and can be wiped for a
given session on demand via delete_session(), or lost entirely on restart.
"""
import time
import uuid
from dataclasses import dataclass, field
from threading import Lock
from typing import Dict, List, Optional

from backend import config
from backend.models import ActionItemsResult, SummaryResult, Transcript


@dataclass
class RagChunk:
    speaker: str
    start_time: str
    end_time: str
    text: str
    embedding: List[float]


@dataclass
class SessionData:
    session_id: str
    source: str
    transcript: Transcript
    chunks: List[RagChunk] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    # Lazily computed + cached in memory so repeated requests don't recall Gemini.
    summary: Optional[SummaryResult] = None
    action_items: Optional[ActionItemsResult] = None


class SessionStore:
    def __init__(self):
        self._sessions: Dict[str, SessionData] = {}
        self._lock = Lock()

    def create(self, source: str, transcript: Transcript, chunks: List[RagChunk]) -> str:
        session_id = str(uuid.uuid4())
        with self._lock:
            self._sessions[session_id] = SessionData(
                session_id=session_id,
                source=source,
                transcript=transcript,
                chunks=chunks,
            )
        return session_id

    def get(self, session_id: str) -> Optional[SessionData]:
        self._evict_expired()
        with self._lock:
            return self._sessions.get(session_id)

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def _evict_expired(self):
        cutoff = time.time() - config.SESSION_TTL_SECONDS
        with self._lock:
            expired = [sid for sid, s in self._sessions.items() if s.created_at < cutoff]
            for sid in expired:
                self._sessions.pop(sid, None)


# Single process-wide instance used by the FastAPI app
store = SessionStore()
