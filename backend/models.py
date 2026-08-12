from typing import List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Transcript schema (this is also handed to Gemini as response_schema so the
# model is forced to return JSON in exactly this shape).
# ---------------------------------------------------------------------------

class TranscriptSegment(BaseModel):
    speaker: str = Field(
        description="Speaker label. Use the real name if it is stated or clearly "
        "inferable in the audio (e.g. someone is addressed by name or introduces "
        "themselves). Otherwise use 'Speaker 1', 'Speaker 2', etc. Never invent a "
        "name that is not evidenced in the recording."
    )
    start_time: str = Field(description="Timestamp the segment starts at, formatted mm:ss or hh:mm:ss")
    text: str = Field(description="Verbatim spoken text for this segment")


class Transcript(BaseModel):
    speakers: List[str] = Field(description="Unique list of every speaker label used in segments")
    segments: List[TranscriptSegment]
    language: Optional[str] = Field(default=None, description="Primary spoken language detected")


# ---------------------------------------------------------------------------
# Speaker roster (pass 1 of transcription) - locks in consistent labels
# before the full transcript (pass 2) is generated against them.
# ---------------------------------------------------------------------------

class SpeakerProfile(BaseModel):
    label: str = Field(
        description="The speaker's real name if explicitly stated or clearly addressed by "
        "another speaker in the recording, otherwise 'Speaker 1', 'Speaker 2', etc. in order "
        "of first appearance. Never invent a name that isn't evidenced in the audio."
    )
    identifying_cues: str = Field(
        description="Brief internal notes to keep this speaker's identity consistent later: "
        "e.g. voice pitch/tone, how they're addressed, role, or topic they own. Not shown to end users."
    )


class SpeakerRoster(BaseModel):
    speakers: List[SpeakerProfile]


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

class SummaryResult(BaseModel):
    overview: str = Field(description="2-4 sentence high level overview of the whole conversation")
    key_points: List[str] = Field(description="Bullet list of the main topics/points discussed")
    decisions: List[str] = Field(
        default_factory=list,
        description="Concrete decisions that were made. Empty list if none were made.",
    )


# ---------------------------------------------------------------------------
# Action items
# ---------------------------------------------------------------------------

class ActionItem(BaseModel):
    description: str = Field(description="The concrete task or follow-up")
    owner: Optional[str] = Field(
        default=None, description="Who is responsible for it, if explicitly stated. Null if unclear."
    )
    raised_by: str = Field(description="Speaker who raised/mentioned this item")
    timestamp: str = Field(description="Timestamp it was discussed, matching transcript format")


class ActionItemsResult(BaseModel):
    action_items: List[ActionItem] = Field(
        default_factory=list,
        description="All concrete action items/tasks/follow-ups. Empty list if none were mentioned "
        "- never invent items that weren't discussed.",
    )


# ---------------------------------------------------------------------------
# API request/response models
# ---------------------------------------------------------------------------

class YoutubeTranscribeRequest(BaseModel):
    youtube_url: str


class TranscribeResponse(BaseModel):
    session_id: str
    transcript: Transcript
    source: str  # filename or youtube url


class ChatRequest(BaseModel):
    session_id: str
    question: str


class SourceRef(BaseModel):
    speaker: str
    start_time: str
    text: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceRef]


class SessionInfo(BaseModel):
    session_id: str
    source: str
    num_segments: int
    created_at: float


class SummaryResponse(BaseModel):
    summary: SummaryResult


class ActionItemsResponse(BaseModel):
    result: ActionItemsResult
