import json
import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="AI Transcript & RAG Agent", page_icon="🎙️", layout="wide")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "transcript" not in st.session_state:
    st.session_state.transcript = None
if "source" not in st.session_state:
    st.session_state.source = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {question, answer, sources}


def reset_session():
    st.session_state.session_id = None
    st.session_state.transcript = None
    st.session_state.source = None
    st.session_state.chat_history = []


st.title("🎙️ AI Transcript & RAG Agent")
st.caption(
    "Upload audio/video or paste a YouTube URL to get a speaker-diarized, timestamped "
    "transcript via Gemini, then chat with it. Nothing is stored permanently — "
    "everything lives only in this session."
)

# ---------------------------------------------------------------------------
# Sidebar: session controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Session")
    if st.session_state.session_id:
        st.success(f"Active session\n\n`{st.session_state.session_id[:8]}...`")
        st.write(f"**Source:** {st.session_state.source}")
        st.write(f"**Segments:** {len(st.session_state.transcript['segments'])}")
        if st.button("🗑️ Delete Transcript / Clear Session", use_container_width=True):
            try:
                requests.delete(f"{BACKEND_URL}/session/{st.session_state.session_id}", timeout=10)
            except Exception:
                pass
            reset_session()
            st.rerun()
    else:
        st.info("No active session yet. Transcribe something to start.")

# ---------------------------------------------------------------------------
# Step 1: Input (upload or YouTube URL) — only shown if no active session
# ---------------------------------------------------------------------------
if not st.session_state.session_id:
    tab_upload, tab_youtube = st.tabs(["📁 Upload file", "▶️ YouTube URL"])

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload audio or video", type=["mp3", "wav", "mp4", "m4a", "mov", "webm"]
        )
        if uploaded and st.button("Transcribe file", type="primary"):
            with st.spinner("Uploading to Gemini and transcribing... this can take a minute for longer media."):
                try:
                    files = {"file": (uploaded.name, uploaded.getvalue())}
                    resp = requests.post(f"{BACKEND_URL}/transcribe/file", files=files, timeout=600)
                    resp.raise_for_status()
                    data = resp.json()
                    st.session_state.session_id = data["session_id"]
                    st.session_state.transcript = data["transcript"]
                    st.session_state.source = data["source"]
                    st.rerun()
                except requests.exceptions.HTTPError as e:
                    st.error(f"Transcription failed: {e.response.json().get('detail', str(e))}")
                except Exception as e:
                    st.error(f"Transcription failed: {e}")

    with tab_youtube:
        yt_url = st.text_input("Public YouTube video URL", placeholder="https://www.youtube.com/watch?v=...")
        if yt_url and st.button("Transcribe YouTube video", type="primary"):
            with st.spinner("Fetching and transcribing video via Gemini..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/transcribe/youtube",
                        data={"youtube_url": yt_url},
                        timeout=600,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    st.session_state.session_id = data["session_id"]
                    st.session_state.transcript = data["transcript"]
                    st.session_state.source = data["source"]
                    st.rerun()
                except requests.exceptions.HTTPError as e:
                    st.error(f"Transcription failed: {e.response.json().get('detail', str(e))}")
                except Exception as e:
                    st.error(f"Transcription failed: {e}")

# ---------------------------------------------------------------------------
# Step 2: Transcript viewer + Step 3: RAG chat
# ---------------------------------------------------------------------------
if st.session_state.session_id:
    col_transcript, col_chat = st.columns([1, 1])

    with col_transcript:
        st.subheader("📝 Transcript")
        st.download_button(
            "⬇️ Download transcript (JSON)",
            data=json.dumps(st.session_state.transcript, indent=2),
            file_name="transcript.json",
            mime="application/json",
        )
        with st.container(height=550, border=True):
            for seg in st.session_state.transcript["segments"]:
                st.markdown(f"**[{seg['start_time']}] {seg['speaker']}:** {seg['text']}")

    with col_chat:
        st.subheader("💬 Chat with the transcript")

        quick_col1, quick_col2 = st.columns(2)
        with quick_col1:
            if st.button("📋 Summary", use_container_width=True):
                with st.spinner("Summarizing full transcript..."):
                    try:
                        resp = requests.get(
                            f"{BACKEND_URL}/session/{st.session_state.session_id}/summary", timeout=120
                        )
                        resp.raise_for_status()
                        s = resp.json()["summary"]
                        lines = [s["overview"], "", "**Key points:**"] + [f"- {p}" for p in s["key_points"]]
                        if s["decisions"]:
                            lines += ["", "**Decisions:**"] + [f"- {d}" for d in s["decisions"]]
                        st.session_state.chat_history.append(
                            {"question": "Summarize the conversation.", "answer": "\n".join(lines), "sources": []}
                        )
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to generate summary: {e}")
        with quick_col2:
            if st.button("✅ Action items", use_container_width=True):
                with st.spinner("Scanning full transcript for action items..."):
                    try:
                        resp = requests.get(
                            f"{BACKEND_URL}/session/{st.session_state.session_id}/action-items", timeout=120
                        )
                        resp.raise_for_status()
                        items = resp.json()["result"]["action_items"]
                        if not items:
                            answer = "No clear action items were mentioned in this transcript."
                            sources = []
                        else:
                            answer = "\n".join(
                                f"- **{i['description']}**"
                                + (f" — owner: {i['owner']}" if i["owner"] else "")
                                + f" (raised by {i['raised_by']}, {i['timestamp']})"
                                for i in items
                            )
                            sources = [
                                {"speaker": i["raised_by"], "start_time": i["timestamp"], "text": i["description"]}
                                for i in items
                            ]
                        st.session_state.chat_history.append(
                            {"question": "What are the action items?", "answer": answer, "sources": sources}
                        )
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to extract action items: {e}")

        for turn in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(turn["question"])
            with st.chat_message("assistant"):
                st.write(turn["answer"])
                if turn["sources"]:
                    with st.expander("Sources"):
                        for s in turn["sources"]:
                            st.markdown(f"- **[{s['start_time']}] {s['speaker']}:** {s['text']}")

        question = st.chat_input("Ask something about the transcript...")
        if question:
            st.session_state.chat_history.append({"question": question, "answer": None, "sources": []})
            with st.spinner("Thinking..."):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/chat",
                        json={"session_id": st.session_state.session_id, "question": question},
                        timeout=120,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    st.session_state.chat_history[-1]["answer"] = data["answer"]
                    st.session_state.chat_history[-1]["sources"] = data["sources"]
                except Exception as e:
                    st.session_state.chat_history[-1]["answer"] = f"Error: {e}"
            st.rerun()
