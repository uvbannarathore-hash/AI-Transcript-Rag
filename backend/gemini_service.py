"""
All direct interaction with the Google Gemini API lives here, so the rest of
the app never touches the SDK directly.
"""
import time
import json
from typing import List, Optional

from google import genai
from google.genai import types

from backend import config
from backend.models import (
    ActionItemsResult,
    SpeakerRoster,
    SummaryResult,
    Transcript,
)

_client: Optional[genai.Client] = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to your .env file.")
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


ROSTER_PROMPT = """You are an expert audio/video diarization engine.

Listen to the ENTIRE recording once, start to finish, and identify every
distinct speaker/voice. Do not transcribe yet - just build the speaker roster.

Rules:
1. List speakers in the order they first speak.
2. Use a speaker's REAL NAME if either of these is true:
   a) It is a DIRECT statement - someone is addressed by name ("Hi Nitish"),
      or introduces themselves ("This is Yuvraj speaking").
   b) It is an unambiguous SELF-REFERENCE in the third person, where the
      name appears in the same sentence/breath as the speaker describing
      their own situation, status, or request - a pattern common in formal
      contexts (certificates, forms, identity/pension verification). For
      example, if a speaker says (in any language/script) "I need proof
      that I'm alive, so the pension doesn't stop - that Vijay Singh is
      alive," the name "Vijay Singh" IS that speaker's real name, because
      the same clause describes both "my own status" and "Vijay Singh" as
      one and the same fact. Treat a name in a different script as the same
      name if it's a transliteration match (e.g. "विजय सिंह" = "Vijay Singh").
   NEVER invent or guess a name that has neither kind of support above.
3. If a speaker's name is not evidenced by (a) or (b) anywhere in the audio,
   label them "Speaker 1", "Speaker 2", etc., in order of first appearance.
4. Each distinct human voice gets exactly ONE entry. Do not split the same
   person into two speakers, and do not merge two different people into one.
5. For identifying_cues, jot brief internal notes (voice pitch/tone, how
   others address them, what topic they tend to talk about, and - if the
   name came from rule 2b rather than a direct statement - note that it was
   inferred and from which line) purely so the same identity can be tracked
   consistently through the rest of the audio.

Return only the structured speaker roster.
"""

TRANSCRIBE_PROMPT_TEMPLATE = """You are an expert audio/video transcription engine.

You have already identified the fixed speaker roster for this recording:
{roster}

Now listen to the entire recording and produce the full transcript. Follow
these rules strictly:

1. Split the audio into natural speech segments (one segment per speaker turn).
2. For every segment give: the speaker, the start timestamp (mm:ss, or hh:mm:ss
   if over an hour), and the exact spoken text.
3. Use ONLY the exact speaker labels from the roster above for every segment.
   Do not rename, merge, split, or introduce variants of a roster label (e.g.
   if the roster says "Nitish", always use exactly "Nitish", never "Speaker 2"
   or "Nitesh" for the same person). Only add a label outside the roster if a
   genuinely new voice appears that the roster missed - if so, label it the
   next unused "Speaker N".
4. Keep speaker labels perfectly consistent across the whole transcript - the
   same person keeps the same label every single time they speak, even if
   there are long gaps between their turns.
5. Text must be an accurate, verbatim transcription of what is said (light
   cleanup of filler is fine, but do not paraphrase or summarize).
6. Cover the entire duration of the media, start to finish.

Return only the structured transcript data.
"""


def _wait_for_file_active(client: genai.Client, file_obj, timeout_s: int = 300):
    """Gemini processes uploaded media asynchronously; poll until ACTIVE."""
    start = time.time()
    f = file_obj
    while f.state.name == "PROCESSING":
        if time.time() - start > timeout_s:
            raise TimeoutError("Gemini took too long to process the uploaded file.")
        time.sleep(2)
        f = client.files.get(name=f.name)
    if f.state.name == "FAILED":
        raise RuntimeError(f"Gemini failed to process the uploaded file: {f.state}")
    return f


def _identify_roster(client: genai.Client, media_part) -> SpeakerRoster:
    response = client.models.generate_content(
        model=config.TRANSCRIBE_MODEL,
        contents=[media_part, ROSTER_PROMPT],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SpeakerRoster,
            temperature=0.0,
        ),
    )
    data = json.loads(response.text)
    return SpeakerRoster.model_validate(data)


def _transcribe_against_roster(client: genai.Client, media_part, roster: SpeakerRoster) -> Transcript:
    roster_text = "\n".join(
        f"- {s.label}: {s.identifying_cues}" for s in roster.speakers
    ) or "(no speakers detected)"
    prompt = TRANSCRIBE_PROMPT_TEMPLATE.format(roster=roster_text)

    response = client.models.generate_content(
        model=config.TRANSCRIBE_MODEL,
        contents=[media_part, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=Transcript,
            temperature=0.1,
        ),
    )
    return _parse_transcript_response(response)


def transcribe_local_file(file_path: str, mime_type: str) -> Transcript:
    """Upload a local audio/video file to Gemini and get back a diarized transcript.

    Two-pass: first lock in a speaker roster, then transcribe against it, so
    the same person keeps the same label throughout instead of drifting.
    """
    client = get_client()

    uploaded = client.files.upload(file=file_path, config={"mime_type": mime_type})
    uploaded = _wait_for_file_active(client, uploaded)

    try:
        roster = _identify_roster(client, uploaded)
        return _transcribe_against_roster(client, uploaded, roster)
    finally:
        # Don't keep audio/video sitting in Gemini's file storage.
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def transcribe_youtube_url(youtube_url: str) -> Transcript:
    """Transcribe a public YouTube video by referencing its URL directly (no local download)."""
    client = get_client()
    part = types.Part(file_data=types.FileData(file_uri=youtube_url))

    roster = _identify_roster(client, part)
    return _transcribe_against_roster(client, part, roster)


def _parse_transcript_response(response) -> Transcript:
    text = response.text
    try:
        data = json.loads(text)
        return Transcript.model_validate(data)
    except Exception as e:
        raise RuntimeError(f"Gemini returned an unparseable transcript: {e}\nRaw: {text[:500]}")


def _transcript_to_text(transcript: Transcript) -> str:
    """Full-fidelity plain text rendering of the transcript, used as context
    for tasks that need the WHOLE conversation (summary, action items) rather
    than a top-k retrieval subset."""
    return "\n".join(f"[{s.start_time}] {s.speaker}: {s.text}" for s in transcript.segments)


def embed_text(text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> List[float]:
    client = get_client()
    result = client.models.embed_content(
        model=config.EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return result.embeddings[0].values


def embed_texts(texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
    client = get_client()
    result = client.models.embed_content(
        model=config.EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return [e.values for e in result.embeddings]


RAG_SYSTEM_PROMPT = """You are a transcript Q&A assistant. You must answer the
user's question using ONLY the transcript excerpts provided below as context.

CRITICAL - cross-script name matching: the transcript may be in a different
script than the question (e.g. transcript in Devanagari/Hindi, question in
Latin/English, or vice versa). A name written in one script and its
transliteration in another script are THE SAME NAME - never treat them as
different entities. For example "विजय सिंह" and "Vijay Singh" are the exact
same name; "नितीश" and "Nitish" are the exact same name. Always transliterate
mentally before deciding whether a name is "in the transcript."

Rules:
- Do not use any outside knowledge beyond the transcript. Do not fabricate
  facts that have zero basis in the transcript.
- Read the ENTIRE transcript excerpts carefully and connect information
  across turns before concluding something isn't mentioned. Specifically:
  - People often refer to themselves in the third person or by full name in
    formal contexts (certificates, forms, official identification, pensions,
    verification calls). If a speaker explains why THEY personally need a
    document/action tied to a name - especially when the name appears in the
    SAME sentence or breath as "I"/"me"/"मेरे"/"मेरा" - that IS strong
    evidence that speaker's identity is that name. State this conclusion
    directly - do not withhold it just because there was no explicit
    "My name is ___" introduction.
  - Resolve pronouns ("he", "she", "it", "that", "उसका", "वो") using the
    surrounding turns before answering.
- If a fact is a reasonable inference from context rather than an explicit
  statement, GIVE the inferred answer and briefly say it's inferred (e.g.
  "Speaker 2 is very likely Vijay Singh, based on ..."). Do not default to
  "not mentioned" just because the connection takes one logical step or a
  script/transliteration conversion.
- Only say the transcript doesn't cover something if, after this careful
  reading, there truly is no relevant information or inferable connection at all.
- When you state a fact from the transcript, cite the speaker and timestamp
  it came from, e.g. "(Nitish, 12:42)".
- Keep answers concise and directly responsive to the question.
- For "summarize" or "main decisions" style questions, synthesize across all
  provided excerpts.

Worked example (this is a demonstration of the reasoning pattern, not part
of the real transcript below):
  Excerpt: [05:10] Speaker A: मेरे को जीवित होने का प्रमाण पत्र चाहिए, ताकि
  पेंशन बंद ना हो कि रमेश गुप्ता जिंदा है।
  (translation for reference: "I need a certificate of being alive, so the
  pension doesn't stop, [proving] that Ramesh Gupta is alive.")
  Question: "Who is Ramesh Gupta?"
  Good answer: "Speaker A is very likely Ramesh Gupta - at 05:10 they explain
  they personally need a life certificate 'so the pension doesn't stop,
  [proving] that Ramesh Gupta is alive,' naming themselves in the same
  breath as describing their own certificate. (Speaker A, 05:10)"
  Bad answer (do NOT do this): "The transcript does not mention Ramesh Gupta."
  ^ This is wrong: "रमेश गुप्ता" and "Ramesh Gupta" are the same name across
  scripts, and the self-reference pattern above should have been caught.

Transcript excerpts:
{context}

Question: {question}
"""


REVIEW_PROMPT_TEMPLATE = """You previously drafted an answer to a question
about a transcript. Before finalizing it, review your own draft carefully -
this is a self-check step, not a new question.

Transcript excerpts:
{context}

Question: {question}

Draft answer:
{draft}

Re-examine the draft against the transcript one more time, specifically
checking for these easy-to-miss cases regardless of what language the
question or transcript is in:
1. Cross-script name matching: a name in the question and a name in the
   transcript might be the same name written in a different script or
   transliteration (e.g. Devanagari vs Latin spelling). Those are the SAME
   name, not different people - don't treat a script difference as absence.
2. Third-person self-reference: a speaker may describe their own situation
   using their own name in the third person while explaining something
   about themselves (common in certificates, forms, identity/pension
   verification). That IS the speaker's identity, not "not mentioned."
3. Pronoun resolution: pronouns may point to a person or fact named
   elsewhere in the transcript - resolve them before concluding something
   is absent.

If the draft incorrectly claimed something "isn't mentioned" or similar when
it's actually resolvable through one of the checks above, rewrite it with the
correct, direct answer (cite the speaker/timestamp, and note if it's an
inference rather than an explicit statement). If the draft was already
correct and complete, return it unchanged.

Respond in the same language as the draft answer. Return ONLY the final
answer text - no preamble, no explanation of what you changed.
"""


def generate_rag_answer(question: str, context_chunks: List[dict]) -> str:
    client = get_client()

    context = "\n\n".join(
        f"[{c['start_time']} - {c.get('end_time', c['start_time'])}] {c['speaker']}: {c['text']}"
        for c in context_chunks
    )
    prompt = RAG_SYSTEM_PROMPT.format(context=context, question=question)

    draft_response = client.models.generate_content(
        model=config.CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    draft = draft_response.text.strip()

    # Self-review pass: instead of guessing question intent/language with
    # regex, let the model itself re-check its own draft against the
    # transcript for cross-script matches, self-references, and pronouns.
    # This works the same regardless of what language the question was asked
    # in, with no hardcoded patterns to keep in sync.
    review_prompt = REVIEW_PROMPT_TEMPLATE.format(context=context, question=question, draft=draft)
    review_response = client.models.generate_content(
        model=config.CHAT_MODEL,
        contents=review_prompt,
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return review_response.text.strip()


def full_transcript_context_items(transcript: Transcript) -> List[dict]:
    """Every segment as its own context item, in transcript order - used when
    the whole transcript is small enough to just hand to Gemini directly
    instead of relying on similarity retrieval (see WHOLE_TRANSCRIPT_CHAR_LIMIT)."""
    return [
        {"speaker": s.speaker, "start_time": s.start_time, "end_time": s.start_time, "text": s.text}
        for s in transcript.segments
    ]


SUMMARY_PROMPT_TEMPLATE = """You are summarizing a full conversation transcript.
Base your summary ONLY on the transcript below - do not use outside knowledge
or invent anything that wasn't said.

Transcript:
{transcript}

Produce:
- overview: a 2-4 sentence high-level overview of what the conversation was about.
- key_points: the main topics/points discussed, as a bullet list.
- decisions: concrete decisions that were explicitly made. Leave this empty
  if the transcript doesn't contain any clear decisions - do not invent any.
"""


def generate_summary(transcript: Transcript) -> SummaryResult:
    """Summarize using the FULL transcript as context (not top-k RAG chunks) so
    nothing gets left out."""
    client = get_client()
    prompt = SUMMARY_PROMPT_TEMPLATE.format(transcript=_transcript_to_text(transcript))

    response = client.models.generate_content(
        model=config.CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SummaryResult,
            temperature=0.2,
        ),
    )
    return SummaryResult.model_validate(json.loads(response.text))


ACTION_ITEMS_PROMPT_TEMPLATE = """You are extracting action items from a
conversation transcript. Base this ONLY on the transcript below - do not use
outside knowledge or invent items that weren't actually discussed.

Transcript:
{transcript}

An action item is a concrete task, follow-up, or next step someone mentions
needs to happen (e.g. "I'll set up the Docker container by Friday", "can you
send over the report", "let's schedule a follow-up call"). For each one give:
- description: the task itself, phrased concisely.
- owner: who is responsible for it, ONLY if explicitly stated or clearly
  implied (e.g. "I'll do X" -> the speaker is the owner). Use null if it's
  genuinely unclear who owns it.
- raised_by: the speaker who mentioned/raised this item.
- timestamp: the timestamp (matching the transcript's format) where it was discussed.

If the transcript contains no clear action items, return an empty list -
do not fabricate any.
"""


def extract_action_items(transcript: Transcript) -> ActionItemsResult:
    """Extract action items using the FULL transcript as context so items
    scattered anywhere in a long conversation are still caught."""
    client = get_client()
    prompt = ACTION_ITEMS_PROMPT_TEMPLATE.format(transcript=_transcript_to_text(transcript))

    response = client.models.generate_content(
        model=config.CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ActionItemsResult,
            temperature=0.1,
        ),
    )
    return ActionItemsResult.model_validate(json.loads(response.text))