import html
import os
import time
import streamlit as st
from dotenv import load_dotenv

from utils.audio_processor import process_input, save_uploaded_file
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="INSIGHTSCRIPT — AI Meeting Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Secrets / Env Helper ───────────────────────────────────────────────────────
def load_secret(key: str, default: str = "") -> str:
    val = os.getenv(key, "")
    if not val:
        try:
            val = st.secrets.get(key, default)
        except Exception:
            val = default
    if val and not os.getenv(key):
        os.environ[key] = str(val)
    return str(val or default)


load_secret("MISTRAL_API_KEY")
load_secret("SARVAM_API_KEY")
load_secret("WHISPER_MODEL", "small")
load_secret("SARVAM_STT_MODEL", "saaras:v2.5")

# ─── Sample Demo Data ───────────────────────────────────────────────────────────
SAMPLE_TRANSCRIPT = """[00:00] Priya: Good morning everyone. Let's kick off the Q4 product launch sync. First, where are we on the mobile checkout redesign?
[00:25] Rahul: The new payment flow is 95% complete. We fixed the UPI timeout bug yesterday. I'll push the final PR by Wednesday evening for QA.
[00:52] Priya: Awesome. Maya, is the QA regression suite ready?
[01:05] Maya: Yes, automated tests are ready. We'll run the full suite on Thursday morning and aim to sign off by Friday 3 PM. One open question: do we want to enable Apple Pay in the v2.1 release or hold it for v2.2?
[01:35] Priya: Let's hold Apple Pay for v2.2 so we don't risk delaying the Q4 launch. Everyone aligned on that?
[01:48] Rahul: Agreed, keeping scope tight makes sense.
[01:55] Maya: Sounds good. Also, marketing needs final screenshots by Monday next week for the landing page.
[02:10] Priya: Got it. I'll coordinate with the design team to deliver the screenshots to marketing by Monday noon. Let's reconvene on Friday at 4 PM for the launch readiness check."""

DEMO_RESULT = {
    "title": "Q4 Product Launch & Checkout Redesign Sync",
    "transcript": SAMPLE_TRANSCRIPT,
    "summary": (
        "- **Mobile Checkout Redesign:** Rahul confirmed the new payment flow is 95% complete, with the UPI timeout bug resolved and the final PR scheduled for Wednesday evening.\n"
        "- **QA & Release Sign-off:** Maya's automated regression suite is ready to run Thursday morning, targeting sign-off by Friday 3:00 PM.\n"
        "- **Scope Decision:** The team agreed to defer Apple Pay integration to v2.2 to protect the Q4 launch timeline.\n"
        "- **Marketing Assets:** Priya will coordinate with the design team to deliver final product screenshots by Monday noon.\n"
        "- **Next Checkpoint:** Launch readiness check scheduled for Friday at 4:00 PM."
    ),
    "action_items": (
        "1. **Push final checkout redesign PR for QA**\n   - Owner: Rahul\n   - Deadline: Wednesday evening\n"
        "2. **Run full QA regression suite and sign off**\n   - Owner: Maya\n   - Deadline: Friday 3:00 PM\n"
        "3. **Deliver final screenshots to marketing**\n   - Owner: Priya (with Design)\n   - Deadline: Monday noon"
    ),
    "key_decisions": (
        "1. Defer Apple Pay support to v2.2 to keep the Q4 launch on schedule.\n"
        "2. Hold the launch readiness check on Friday at 4:00 PM."
    ),
    "open_questions": (
        "1. Confirm exact v2.2 target date for Apple Pay integration after Q4 launch sign-off."
    ),
    "rag_chain": None,
    "is_demo": True,
}


def demo_answer(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ["action", "task", "rahul", "maya", "priya", "who", "deadline"]):
        return (
            "Here are the action items from the meeting:\n"
            "• **Rahul**: Push the final checkout redesign PR by Wednesday evening.\n"
            "• **Maya**: Run the QA regression suite on Thursday and sign off by Friday 3 PM.\n"
            "• **Priya**: Deliver final screenshots to marketing by Monday noon."
        )
    if any(w in q for w in ["decision", "apple pay", "scope", "v2.2"]):
        return (
            "The team decided to **defer Apple Pay to v2.2** so the Q4 launch is not delayed, "
            "and to reconvene on **Friday at 4 PM** for the launch readiness check."
        )
    if any(w in q for w in ["blocker", "question", "open", "issue", "bug"]):
        return (
            "The UPI timeout bug has already been fixed. The main open topic is scheduling "
            "the exact v2.2 target for Apple Pay integration after the Q4 launch."
        )
    return (
        "In the Q4 Product Launch Sync, Rahul reported the mobile checkout redesign is 95% complete, "
        "Maya is running QA on Thursday for a Friday 3 PM sign-off, Apple Pay was deferred to v2.2, "
        "and Priya will send marketing screenshots by Monday noon."
    )


# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --surface-2: #1a1a25;
    --border: #2a2a3a;
    --accent: #7c3aed;
    --accent-glow: #9f67ff;
    --accent-2: #06b6d4;
    --text: #e8e8f0;
    --text-muted: #8b8bb5;
    --success: #10b981;
    --warning: #f59e0b;
    --danger: #ef4444;
}

html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

.stApp {
    background: var(--bg) !important;
}

.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    background-image:
        linear-gradient(rgba(124, 58, 237, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(124, 58, 237, 0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Syne', sans-serif !important;
    color: var(--text) !important;
}

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2rem, 4.5vw, 3.2rem);
    font-weight: 800;
    line-height: 1.1;
    margin: 0;
    background: linear-gradient(135deg, #ffffff 0%, var(--accent-glow) 50%, var(--accent-2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--text-muted);
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin-top: 0.45rem;
}

.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 0.85rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}

.card:hover {
    border-color: var(--accent);
}

.card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, var(--accent), var(--accent-2));
}

.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* Styled native bordered containers for markdown cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 0.35rem 0.5rem !important;
    transition: border-color 0.2s !important;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: var(--accent) !important;
}

.badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.badge-purple { background: rgba(124,58,237,0.2); color: var(--accent-glow); border: 1px solid rgba(124,58,237,0.35); }
.badge-cyan   { background: rgba(6,182,212,0.15); color: var(--accent-2);    border: 1px solid rgba(6,182,212,0.35); }
.badge-green  { background: rgba(16,185,129,0.15); color: var(--success);    border: 1px solid rgba(16,185,129,0.35); }
.badge-amber  { background: rgba(245,158,11,0.15); color: var(--warning);    border: 1px solid rgba(245,158,11,0.35); }

.stTextInput > div > div > input,
.stTextArea > div > div > textarea,
.stSelectbox > div > div {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
}

.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(124,58,237,0.2) !important;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(135deg, var(--accent), #5b21b6) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.05em !important;
    padding: 0.55rem 1.1rem !important;
    transition: all 0.2s !important;
    text-transform: uppercase !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(124,58,237,0.4) !important;
}

.stButton > button[kind="secondary"],
.stDownloadButton > button[kind="secondary"] {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
}

.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button[kind="secondary"]:hover {
    border-color: var(--accent) !important;
    box-shadow: 0 4px 14px rgba(124,58,237,0.2) !important;
}

/* File uploader */
[data-testid="stFileUploader"] section {
    background: var(--surface-2) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 10px !important;
}

/* Radio & Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
    background: transparent !important;
}

.stTabs [data-baseweb="tab"] {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-muted) !important;
    font-size: 0.75rem !important;
    padding: 0.35rem 0.75rem !important;
}

.stTabs [aria-selected="true"] {
    border-color: var(--accent) !important;
    color: var(--text) !important;
    background: rgba(124,58,237,0.18) !important;
}

/* Progress / Status */
.status-bar {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.65rem 0.9rem;
    background: var(--surface-2);
    border-radius: 8px;
    margin: 0.35rem 0;
    border: 1px solid var(--border);
    font-size: 0.78rem;
}

.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}

.dot-active   { background: var(--accent-glow); box-shadow: 0 0 8px var(--accent-glow); animation: pulse 1.5s infinite; }
.dot-done     { background: var(--success); }
.dot-pending  { background: var(--border); }

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.4; }
}

/* Chat */
.chat-container {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem;
    max-height: 440px;
    overflow-y: auto;
    margin-bottom: 1rem;
}

.chat-msg {
    margin-bottom: 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
}

.chat-label {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
}

.chat-bubble {
    display: inline-block;
    padding: 0.65rem 1rem;
    border-radius: 10px;
    font-size: 0.84rem;
    line-height: 1.65;
    max-width: 90%;
    white-space: pre-wrap;
    word-break: break-word;
}

.user-label  { color: var(--accent-glow); }
.bot-label   { color: var(--accent-2); }

.user-bubble { background: rgba(124,58,237,0.15); border: 1px solid rgba(124,58,237,0.28); align-self: flex-end; }
.bot-bubble  { background: rgba(6,182,212,0.1);  border: 1px solid rgba(6,182,212,0.25); align-self: flex-start; }

hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 1.4rem 0 !important;
}

.transcript-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.15rem;
    font-size: 0.8rem;
    line-height: 1.75;
    max-height: 320px;
    overflow-y: auto;
    color: var(--text);
    white-space: pre-wrap;
    word-break: break-word;
}

.stProgress > div > div > div { background: var(--accent) !important; }
.stSpinner > div { border-top-color: var(--accent) !important; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li { color: var(--text) !important; font-size: 0.86rem; line-height: 1.65; }
label { color: var(--text-muted) !important; font-size: 0.8rem !important; }

::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }
</style>
""",
    unsafe_allow_html=True,
)

# ─── Session State Init ──────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "pipeline_done": False,
    "pipeline_steps": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ─── Helpers ────────────────────────────────────────────────────────────────────
def step_status(steps: dict, key: str) -> str:
    s = steps.get(key, "pending")
    if s == "active":
        return "dot-active"
    if s == "done":
        return "dot-done"
    return "dot-pending"


def render_step_bar(label: str, key: str, icon: str):
    css = step_status(st.session_state.pipeline_steps, key)
    st.markdown(
        f"""
    <div class="status-bar">
        <div class="status-dot {css}"></div>
        <span>{icon} {label}</span>
    </div>""",
        unsafe_allow_html=True,
    )


def reset_session():
    st.session_state.result = None
    st.session_state.chat_history = []
    st.session_state.pipeline_done = False
    st.session_state.pipeline_steps = {}


def build_markdown_report(r: dict) -> str:
    return f"""# {r['title']}

## Summary
{r['summary']}

## Action Items
{r['action_items']}

## Key Decisions
{r['key_decisions']}

## Open Questions
{r['open_questions']}

---

## Full Transcript
{r['transcript']}
"""


def handle_chat_question(question: str):
    q = question.strip()
    if not q or not st.session_state.result:
        return
    r = st.session_state.result
    with st.spinner("Thinking…"):
        if r.get("is_demo") or r.get("rag_chain") is None:
            answer = demo_answer(q)
        else:
            answer = ask_question(r["rag_chain"], q)
    st.session_state.chat_history.append({"role": "user", "content": q})
    st.session_state.chat_history.append({"role": "assistant", "content": answer})


def run_text_pipeline(transcript_text: str, status_container):
    def set_step(k, s):
        st.session_state.pipeline_steps[k] = s

    set_step("audio", "done")
    set_step("transcript", "done")

    status_container.write("🏷️ Generating session title…")
    set_step("title", "active")
    title = generate_title(transcript_text)
    set_step("title", "done")

    status_container.write("📋 Summarising transcript…")
    set_step("summary", "active")
    summary = summarize(transcript_text)
    set_step("summary", "done")

    status_container.write("🔍 Extracting action items, decisions & questions…")
    set_step("extract", "active")
    action_items = extract_action_items(transcript_text)
    decisions = extract_key_decisions(transcript_text)
    questions = extract_questions(transcript_text)
    set_step("extract", "done")

    status_container.write("🧠 Building RAG vector store…")
    set_step("rag", "active")
    rag_chain = build_rag_chain(transcript_text)
    set_step("rag", "done")

    st.session_state.result = {
        "title": title,
        "transcript": transcript_text,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
        "is_demo": False,
    }
    st.session_state.pipeline_done = True


# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="hero-title" style="font-size:1.6rem">🎬 INSIGHT<br>SCRIPT</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="hero-sub">Meeting Intelligence</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<span class="badge badge-purple">Input Source</span>', unsafe_allow_html=True)
    input_mode = st.radio(
        "Source Type",
        ["YouTube / URL", "Upload File", "Paste Transcript"],
        horizontal=True,
        label_visibility="collapsed",
    )

    url_input = ""
    uploaded_file = None
    pasted_transcript = ""

    if input_mode == "YouTube / URL":
        url_input = st.text_input(
            "YouTube or Media URL",
            placeholder="https://youtube.com/watch?v=...",
        )
    elif input_mode == "Upload File":
        uploaded_file = st.file_uploader(
            "Upload Audio / Video",
            type=["mp4", "mp3", "wav", "m4a", "webm", "ogg", "mov", "mkv"],
        )
    else:
        pasted_transcript = st.text_area(
            "Meeting Transcript",
            height=140,
            placeholder="Paste meeting transcript text here...",
        )

    language = st.selectbox("Transcription Language", ["english", "hinglish"], index=0)

    btn_col1, btn_col2 = st.columns([2, 1], gap="small")
    with btn_col1:
        run_btn = st.button("⚡ Analyse", use_container_width=True)
    with btn_col2:
        reset_btn = st.button("🔄 Reset", type="secondary", use_container_width=True)

    if reset_btn:
        reset_session()
        st.rerun()

    st.markdown("---")
    with st.expander("⚙️ API & Model Settings", expanded=False):
        mistral_input = st.text_input(
            "Mistral API Key",
            value=os.getenv("MISTRAL_API_KEY", ""),
            type="password",
            help="Required for summarization, extraction, and RAG chat.",
        )
        sarvam_input = st.text_input(
            "Sarvam API Key (Hinglish)",
            value=os.getenv("SARVAM_API_KEY", ""),
            type="password",
            help="Required only when Language is set to hinglish.",
        )
        whisper_choice = st.selectbox(
            "Whisper Model",
            ["tiny", "base", "small", "medium"],
            index=["tiny", "base", "small", "medium"].index(
                os.getenv("WHISPER_MODEL", "small")
                if os.getenv("WHISPER_MODEL", "small") in ["tiny", "base", "small", "medium"]
                else "small"
            ),
        )
        if mistral_input:
            os.environ["MISTRAL_API_KEY"] = mistral_input.strip()
        if sarvam_input:
            os.environ["SARVAM_API_KEY"] = sarvam_input.strip()
        os.environ["WHISPER_MODEL"] = whisper_choice

    if os.getenv("MISTRAL_API_KEY") or os.getenv("SARVAM_API_KEY"):
        st.markdown('<span class="badge badge-green">● LLM Connected</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge badge-amber">○ API Key Missing (Demo Ready)</span>', unsafe_allow_html=True)

    if st.session_state.pipeline_done:
        st.markdown("---")
        st.markdown('<span class="badge badge-green">Pipeline Status</span>', unsafe_allow_html=True)
        for step, icon, label in [
            ("audio", "🔊", "Audio Processing"),
            ("transcript", "📝", "Transcription"),
            ("title", "🏷️", "Title Generation"),
            ("summary", "📋", "Summarisation"),
            ("extract", "🔍", "Extraction"),
            ("rag", "🧠", "RAG Engine"),
        ]:
            render_step_bar(label, step, icon)


# ─── Main Area ──────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">INSIGHTSCRIPT</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Transcribe · Summarise · Extract · Chat with your meetings</div>',
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Run Pipeline ──────────────────────────────────────────────────────────────
if run_btn:
    has_input = (
        (input_mode == "YouTube / URL" and url_input.strip())
        or (input_mode == "Upload File" and uploaded_file is not None)
        or (input_mode == "Paste Transcript" and pasted_transcript.strip())
    )

    if not has_input:
        st.error("Please provide a YouTube URL, upload an audio/video file, or paste a transcript.")
    elif not (os.getenv("MISTRAL_API_KEY") or os.getenv("SARVAM_API_KEY")):
        st.error("API key is missing. Add MISTRAL_API_KEY or SARVAM_API_KEY in ⚙️ API & Model Settings in the sidebar, or click '✨ Try Sample Demo' below.")
    else:
        reset_session()
        saved_upload_path = None
        try:
            with st.status("⚙️ Running INSIGHTSCRIPT Pipeline…", expanded=True) as status:
                if input_mode == "Paste Transcript":
                    run_text_pipeline(pasted_transcript.strip(), status)
                else:
                    if input_mode == "Upload File":
                        status.write("📁 Saving uploaded media file…")
                        source_target = save_uploaded_file(uploaded_file)
                        saved_upload_path = source_target
                    else:
                        source_target = url_input.strip()

                    status.write("🔊 Processing and chunking audio…")
                    st.session_state.pipeline_steps["audio"] = "active"
                    chunks = process_input(source_target)
                    st.session_state.pipeline_steps["audio"] = "done"

                    status.write(f"📝 Transcribing {len(chunks)} chunk(s) ({language})…")
                    st.session_state.pipeline_steps["transcript"] = "active"
                    transcript = transcribe_all(chunks, language)
                    st.session_state.pipeline_steps["transcript"] = "done"

                    run_text_pipeline(transcript, status)

                status.update(label="✅ Analysis complete!", state="complete", expanded=False)

            time.sleep(0.3)
            st.rerun()

        except Exception as e:
            for k in ["audio", "transcript", "title", "summary", "extract", "rag"]:
                if st.session_state.pipeline_steps.get(k) == "active":
                    st.session_state.pipeline_steps[k] = "pending"
            st.error(f"❌ Pipeline failed: {e}")
        finally:
            if saved_upload_path and os.path.exists(saved_upload_path):
                try:
                    os.remove(saved_upload_path)
                except OSError:
                    pass


# ── Results ──────────────────────────────────────────────────────────────────────
if st.session_state.result:
    r = st.session_state.result

    # Title banner + Export / Reset actions
    title_col, act_col = st.columns([3, 2], gap="medium")
    with title_col:
        demo_badge = ' <span class="badge badge-amber" style="margin-left:0.5rem">Demo Mode</span>' if r.get("is_demo") else ""
        st.markdown(
            f"""
        <div class="card">
            <div class="card-title">📌 Session Title{demo_badge}</div>
            <div style="font-family:'Syne',sans-serif;font-size:1.35rem;font-weight:700;color:var(--text)">
                {html.escape(r['title'])}
            </div>
        </div>""",
            unsafe_allow_html=True,
        )

    with act_col:
        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3, gap="small")
        with b1:
            st.download_button(
                "📥 Report",
                data=build_markdown_report(r),
                file_name="insightscript_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with b2:
            st.download_button(
                "📄 Transcript",
                data=r["transcript"],
                file_name="insightscript_transcript.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with b3:
            if st.button("🗑️ New", type="secondary", use_container_width=True):
                reset_session()
                st.rerun()

    # Top row: summary + transcript
    col1, col2 = st.columns([3, 2], gap="medium")

    with col1:
        with st.container(border=True):
            st.markdown('<div class="card-title">📋 Summary</div>', unsafe_allow_html=True)
            st.markdown(r["summary"])

    with col2:
        word_count = len(r["transcript"].split())
        with st.expander(f"📝 Full Transcript ({word_count} words)", expanded=False):
            st.markdown(
                f'<div class="transcript-box">{html.escape(r["transcript"])}</div>',
                unsafe_allow_html=True,
            )

    # Second row: action items | decisions | questions
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        with st.container(border=True):
            st.markdown('<div class="card-title">✅ Action Items</div>', unsafe_allow_html=True)
            st.markdown(r["action_items"])

    with c2:
        with st.container(border=True):
            st.markdown('<div class="card-title">🔑 Key Decisions</div>', unsafe_allow_html=True)
            st.markdown(r["key_decisions"])

    with c3:
        with st.container(border=True):
            st.markdown('<div class="card-title">❓ Open Questions</div>', unsafe_allow_html=True)
            st.markdown(r["open_questions"])

    st.markdown("---")

    # ── RAG Chat ──────────────────────────────────────────────────────────────
    chat_hdr1, chat_hdr2 = st.columns([4, 1])
    with chat_hdr1:
        st.markdown(
            '<div style="font-family:\'Syne\',sans-serif;font-size:1.2rem;font-weight:700;margin-bottom:0.5rem">💬 Chat with your Meeting</div>',
            unsafe_allow_html=True,
        )
    with chat_hdr2:
        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat", type="secondary", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

    # Quick-ask suggestion buttons
    q_cols = st.columns(4, gap="small")
    suggestions = [
        "Summarize key takeaways",
        "Who has action items?",
        "What decisions were made?",
        "Any open blockers?",
    ]
    for idx, suggestion in enumerate(suggestions):
        with q_cols[idx]:
            if st.button(suggestion, key=f"suggest_{idx}", type="secondary", use_container_width=True):
                handle_chat_question(suggestion)
                st.rerun()

    # Chat history display
    if st.session_state.chat_history:
        chat_html = '<div class="chat-container">'
        for msg in st.session_state.chat_history:
            safe_content = html.escape(msg["content"])
            if msg["role"] == "user":
                chat_html += f"""
                <div class="chat-msg" style="align-items:flex-end">
                    <span class="chat-label user-label">You</span>
                    <div class="chat-bubble user-bubble">{safe_content}</div>
                </div>"""
            else:
                chat_html += f"""
                <div class="chat-msg" style="align-items:flex-start">
                    <span class="chat-label bot-label">🤖 Assistant</span>
                    <div class="chat-bubble bot-bubble">{safe_content}</div>
                </div>"""
        chat_html += "</div>"
        st.markdown(chat_html, unsafe_allow_html=True)
    else:
        st.markdown(
            """
        <div class="card" style="text-align:center;padding:1.5rem">
            <div style="font-size:1.8rem;margin-bottom:0.4rem">💬</div>
            <div style="color:var(--text-muted);font-size:0.85rem">
                Ask anything about your meeting transcript or click a quick question above
            </div>
        </div>""",
            unsafe_allow_html=True,
        )

    # Chat input (auto-clears on submit and supports Enter key)
    user_prompt = st.chat_input("Ask a question about your meeting...")
    if user_prompt:
        handle_chat_question(user_prompt)
        st.rerun()

else:
    # Empty state
    st.markdown(
        """
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:3.5rem 2rem 2rem;text-align:center">
        <div style="font-size:4rem;margin-bottom:1rem">🎬</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.6rem;font-weight:700;color:var(--text);margin-bottom:0.6rem">
            Ready to Analyse
        </div>
        <div style="color:var(--text-muted);font-size:0.86rem;max-width:460px;line-height:1.7">
            Paste a YouTube URL, upload an audio/video file, or paste a transcript in the sidebar, then click <strong>Analyse</strong>.
        </div>
        <div style="margin-top:1.75rem;display:flex;gap:0.8rem;flex-wrap:wrap;justify-content:center">
            <span class="badge badge-purple">Whisper & Sarvam STT</span>
            <span class="badge badge-cyan">Mistral Summarisation</span>
            <span class="badge badge-green">Chroma RAG Chat</span>
        </div>
    </div>""",
        unsafe_allow_html=True,
    )

    _, demo_col, _ = st.columns([1.4, 1.2, 1.4])
    with demo_col:
        if st.button("✨ Try Sample Demo", use_container_width=True):
            if os.getenv("MISTRAL_API_KEY") or os.getenv("SARVAM_API_KEY"):
                try:
                    with st.status("⚙️ Analysing sample meeting…", expanded=True) as status:
                        run_text_pipeline(SAMPLE_TRANSCRIPT, status)
                        status.update(label="✅ Sample analysis ready!", state="complete", expanded=False)
                except Exception as e:
                    st.warning(f"Live LLM failed ({e}); loading offline demo.")
                    st.session_state.result = DEMO_RESULT.copy()
                    st.session_state.pipeline_done = True
            else:
                st.session_state.result = DEMO_RESULT.copy()
                st.session_state.pipeline_steps = {
                    k: "done" for k in ["audio", "transcript", "title", "summary", "extract", "rag"]
                }
                st.session_state.pipeline_done = True
            st.rerun()
