import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
TRANSCRIBE_MODEL = os.getenv("TRANSCRIBE_MODEL", "gemini-3.6-flash")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.6-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-2-preview")

# How many transcript segments to merge into one retrievable RAG chunk
CHUNK_WINDOW = 5
# How many chunks to pull into context per question (or for the "sources" citation
# list even when the full transcript is used for answering - see WHOLE_TRANSCRIPT_CHAR_LIMIT)
TOP_K = 5

# Below this many characters of total transcript text, /chat skips top-k
# similarity retrieval entirely and hands Gemini the FULL transcript as
# context for regular Q&A too. Similarity search is a lossy approximation -
# it can miss answers that require connecting facts across the transcript
# (e.g. a speaker referring to themselves in the third person). For most
# single calls/meetings the whole transcript comfortably fits Gemini's
# context window, so there's no reason to risk it. Retrieval is still used
# for genuinely long transcripts (multi-hour recordings) to keep prompts sane.
WHOLE_TRANSCRIPT_CHAR_LIMIT = 20000

# Keywords that trigger "whole transcript" handling in /chat instead of
# top-k embedding retrieval (summaries/action items need full coverage,
# not the 5 most semantically-similar snippets).
SUMMARY_INTENT_KEYWORDS = (
    "summar", "overview", "main point", "main topic", "key point",
    "key decision", "main decision", "takeaway", "recap", "gist",
)
ACTION_ITEM_INTENT_KEYWORDS = (
    "action item", "to-do", "todo", "to do", "follow up", "follow-up",
    "next step", "task", "assigned",
)

# Allowed upload extensions
ALLOWED_AUDIO_VIDEO_EXT = {".mp3", ".wav", ".mp4", ".m4a", ".mov", ".webm"}

# Session TTL (seconds) - sessions older than this are dropped on access/cleanup
SESSION_TTL_SECONDS = 60 * 60 * 4  # 4 hours

if not GEMINI_API_KEY:
    # Don't crash on import (e.g. during docs generation), but calls will fail loudly.
    print("[config] WARNING: GEMINI_API_KEY is not set. Set it in your .env file.")