"""
Blog AI Agent – Streamlit Frontend
Calls from Simple.py:
  • load_pdf_from_bytes(bytes, label)  → rebuilds RAG index from uploaded PDF
  • get_pdf_chunk_count()              → number of chunks currently indexed
  • run(topic, as_of)                  → full pipeline; returns state dict with "final"
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from datetime import date
from pathlib import Path

# ── make Simple.py importable (same directory) ──
_DIR = Path(__file__).parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))

import streamlit as st

st.set_page_config(
    page_title="Blog AI Agent",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CSS – premium dark theme
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0f1a 0%, #12122a 100%);
    border-right: 1px solid rgba(99,102,241,.25);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

.stApp { background: #07071a; color: #e2e8f0; }

.hero {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 40%, #1e40af 100%);
    border-radius: 16px; padding: 2.5rem 2rem; margin-bottom: 2rem;
    border: 1px solid rgba(99,102,241,.35);
    box-shadow: 0 8px 40px rgba(99,102,241,.18);
}
.hero h1 { font-size: 2.4rem; font-weight: 700; color: #fff; margin: 0; }
.hero p  { font-size: 1.05rem; color: #a5b4fc; margin: .5rem 0 0; }

.card {
    background: rgba(255,255,255,.04);
    border: 1px solid rgba(99,102,241,.2);
    border-radius: 12px; padding: 1.5rem; margin-bottom: 1.25rem;
}

.badge {
    display: inline-block; padding: .25rem .75rem;
    border-radius: 9999px; font-size: .8rem; font-weight: 600; margin: .25rem .1rem;
}
.badge-green  { background:rgba(16,185,129,.2);  color:#6ee7b7; border:1px solid rgba(16,185,129,.4); }
.badge-blue   { background:rgba(99,102,241,.2);  color:#a5b4fc; border:1px solid rgba(99,102,241,.4); }
.badge-purple { background:rgba(168,85,247,.2);  color:#d8b4fe; border:1px solid rgba(168,85,247,.4); }
.badge-orange { background:rgba(245,158,11,.2);  color:#fcd34d; border:1px solid rgba(245,158,11,.4); }

.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    color: #fff !important; border: none !important;
    border-radius: 8px !important; font-weight: 600 !important;
    padding: .7rem 2rem !important; transition: all .2s ease !important;
    box-shadow: 0 4px 15px rgba(99,102,241,.35) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 25px rgba(99,102,241,.55) !important;
}

.stTextArea textarea, .stTextInput input {
    background: rgba(255,255,255,.05) !important;
    border: 1px solid rgba(99,102,241,.3) !important;
    border-radius: 8px !important; color: #e2e8f0 !important;
}

.blog-output {
    background: rgba(255,255,255,.03);
    border: 1px solid rgba(99,102,241,.2);
    border-radius: 12px; padding: 2rem 2.5rem; line-height: 1.8;
}
.blog-output h1,.blog-output h2,.blog-output h3 { color: #a5b4fc; }
.blog-output code {
    background: rgba(99,102,241,.15); border-radius: 4px;
    padding: .1rem .35rem; font-family:'JetBrains Mono',monospace;
    font-size:.88em; color:#c4b5fd;
}
.blog-output pre {
    background:#0d0d1f !important; border:1px solid rgba(99,102,241,.3);
    border-radius:8px; padding:1rem;
}
.blog-output a { color:#818cf8; }

[data-testid="stFileUploader"] {
    border: 2px dashed rgba(99,102,241,.4) !important;
    border-radius: 12px !important;
    background: rgba(99,102,241,.05) !important;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg,#6366f1,#8b5cf6) !important;
}

hr { border-color: rgba(99,102,241,.15) !important; }

.section-hdr {
    font-size:.7rem; font-weight:700; letter-spacing:.12em;
    text-transform:uppercase; color:#6366f1; margin:1.2rem 0 .5rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Load backend once (cached so FAISS index persists across reruns)
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI agent …")
def _load_backend():
    import Simple as _backend  # noqa: F401
    return _backend


def get_backend():
    return _load_backend()


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<div style='text-align:center;padding:1rem 0 1.5rem'>"
        "<span style='font-size:2.8rem'>✍️</span>"
        "<h2 style='color:#a5b4fc;margin:.3rem 0 0;font-size:1.3rem'>Blog AI Agent</h2>"
        "<p style='color:#6366f1;font-size:.8rem;margin:0'>LangGraph · Ollama · FAISS · Tavily</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.divider()

    # ── PDF Upload ──────────────────────────────────────────
    st.markdown("<div class='section-hdr'>📄 Reference PDF (RAG)</div>", unsafe_allow_html=True)
    uploaded_pdf = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        help="Agent retrieves relevant passages from this PDF when writing.",
        key="pdf_uploader",
        label_visibility="collapsed",
    )

    if uploaded_pdf is not None:
        be = get_backend()
        pdf_bytes = uploaded_pdf.read()
        with st.spinner(f"Indexing {uploaded_pdf.name} …"):
            try:
                n = be.load_pdf_from_bytes(pdf_bytes, label=uploaded_pdf.name)
                st.session_state["pdf_name"]   = uploaded_pdf.name
                st.session_state["pdf_chunks"] = n
                st.success(f"✅ Indexed **{n}** chunks", icon="📚")
            except Exception as exc:
                st.error(f"Index failed: {exc}")
    else:
        try:
            be = get_backend()
            n = be.get_pdf_chunk_count()
            if n:
                pname = st.session_state.get("pdf_name", "default PDF")
                st.info(f"📚 **{n}** chunks  ·  {pname}", icon="ℹ️")
            else:
                st.warning("No PDF indexed yet.", icon="⚠️")
        except Exception:
            pass

    st.divider()

    # ── Settings ────────────────────────────────────────────
    st.markdown("<div class='section-hdr'>⚙️ Settings</div>", unsafe_allow_html=True)
    as_of_date    = st.date_input("As-of date", value=date.today(),
                                  help="Used for recency filtering of web evidence.")
    show_metadata = st.checkbox("Show generation metadata", value=True)
    show_evidence = st.checkbox("Show web evidence sources", value=True)

    st.divider()
    st.markdown(
        "<p style='font-size:.75rem;color:#475569;text-align:center'>"
        "Built with LangGraph · Ollama · FAISS<br>Tavily · Streamlit</p>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────
# Main area
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div class='hero'>
  <h1>✍️ Blog AI Agent</h1>
  <p>Generate deep-dive technical blog posts — grounded in your PDF and live web research.</p>
</div>
""", unsafe_allow_html=True)

col_input, col_btn = st.columns([5, 1], gap="small")
with col_input:
    topic = st.text_area(
        "topic",
        placeholder="e.g. Write a blog on Self-Attention mechanisms in Transformers",
        height=90,
        key="topic_input",
        label_visibility="collapsed",
    )
with col_btn:
    st.markdown("<br>", unsafe_allow_html=True)
    generate = st.button("🚀 Generate", use_container_width=True)

st.divider()

# ─────────────────────────────────────────────────────────────
# Generation
# ─────────────────────────────────────────────────────────────
STAGES = [
    (10,  "🔍 Routing request …"),
    (25,  "🌐 Researching the web …"),
    (45,  "🗂️  Planning blog outline …"),
    (65,  "✍️  Writing sections …"),
    (85,  "📝 Compiling final draft …"),
    (100, "✅ Done!"),
]

if generate:
    topic = (topic or "").strip()
    if not topic:
        st.warning("Please enter a topic before generating.", icon="⚠️")
        st.stop()

    be = get_backend()

    prog_box  = st.empty()
    with prog_box.container():
        prog_bar  = st.progress(0, text="Initialising …")
        stage_lbl = st.empty()

    def _advance(idx: int):
        pct, msg = STAGES[min(idx, len(STAGES) - 1)]
        prog_bar.progress(pct, text=msg)
        stage_lbl.markdown(
            f"<p style='color:#a5b4fc;font-size:.9rem;margin:0'>{msg}</p>",
            unsafe_allow_html=True,
        )

    _advance(0)

    result_holder: dict = {}

    def _run_agent():
        try:
            result_holder["out"] = be.run(
                topic=topic,
                as_of=as_of_date.isoformat(),
            )
        except Exception as exc:
            result_holder["err"] = exc

    t = threading.Thread(target=_run_agent, daemon=True)
    t.start()

    stage_idx = 0
    while t.is_alive():
        time.sleep(4)
        if t.is_alive():
            stage_idx = min(stage_idx + 1, len(STAGES) - 2)
            _advance(stage_idx)
    t.join()

    _advance(len(STAGES) - 1)   # Done
    prog_box.empty()

    if "err" in result_holder:
        st.error(f"**Generation failed:** {result_holder['err']}", icon="❌")
        with st.expander("Full traceback"):
            st.code(traceback.format_exc(), language="python")
        st.stop()

    out      = result_holder["out"]
    final_md = out.get("final", "")
    plan     = out.get("plan")

    # ── Meta badges ─────────────────────────────────────────
    if show_metadata and plan:
        mode           = out.get("mode", "—")
        evidence_count = len(out.get("evidence", []))
        pdf_chunks     = be.get_pdf_chunk_count()
        tasks_count    = len(plan.tasks)
        blog_kind      = plan.blog_kind

        mode_cls = {
            "hybrid":      "badge-blue",
            "open_book":   "badge-orange",
            "closed_book": "badge-green",
        }.get(mode, "badge-purple")

        st.markdown(f"""
<div class='card'>
  <p style='color:#94a3b8;font-size:.85rem;margin:0 0 .6rem'>📊 Generation Summary</p>
  <span class='badge badge-purple'>📝 {tasks_count} sections</span>
  <span class='badge {mode_cls}'>🔄 {mode}</span>
  <span class='badge badge-blue'>📚 {pdf_chunks} PDF chunks</span>
  <span class='badge badge-green'>🌐 {evidence_count} web sources</span>
  <span class='badge badge-orange'>🏷 {blog_kind}</span>
  <span class='badge badge-purple'>📅 {as_of_date}</span>
</div>
""", unsafe_allow_html=True)

    # ── Evidence sources ─────────────────────────────────────
    if show_evidence and out.get("evidence"):
        evidence = out["evidence"]
        with st.expander(f"🌐 Web evidence ({len(evidence)} sources)", expanded=False):
            for ev in evidence:
                # handle both Pydantic model and plain dict
                if hasattr(ev, "title"):
                    title, url, snippet, pub = ev.title, ev.url, ev.snippet or "", ev.published_at or ""
                else:
                    title, url, snippet, pub = (
                        ev.get("title", ""), ev.get("url", ""),
                        ev.get("snippet", ""), ev.get("published_at") or "",
                    )
                if url:
                    st.markdown(
                        f"- **[{title or url}]({url})**"
                        + (f"  ·  _{pub}_" if pub else "")
                        + (f"<br><small style='color:#94a3b8'>{snippet[:160]}</small>" if snippet else ""),
                        unsafe_allow_html=True,
                    )

    # ── Blog content ─────────────────────────────────────────
    if final_md:
        blog_title = plan.blog_title if plan else "blog"
        safe_name  = "".join(c if c.isalnum() or c in " _-" else "_" for c in blog_title).strip()

        st.download_button(
            label="⬇️ Download Markdown",
            data=final_md.encode("utf-8"),
            file_name=f"{safe_name}.md",
            mime="text/markdown",
        )

        st.markdown("<div class='blog-output'>", unsafe_allow_html=True)
        st.markdown(final_md, unsafe_allow_html=False)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.warning("No content was generated — try a different topic.", icon="⚠️")

# ─────────────────────────────────────────────────────────────
# Empty state
# ─────────────────────────────────────────────────────────────
else:
    st.markdown("""
<div style='text-align:center;padding:4rem 2rem;color:#475569'>
  <div style='font-size:4rem;margin-bottom:1rem'>🤖</div>
  <h3 style='color:#6366f1;font-weight:600'>Ready to write</h3>
  <p style='max-width:480px;margin:0 auto;line-height:1.7'>
    Upload a reference PDF in the sidebar, type your topic above,<br>
    then press <strong style='color:#a5b4fc'>🚀 Generate</strong>.<br>
    The agent routes, researches, outlines, and writes — all automatically.
  </p>
  <br>
  <div style='display:flex;justify-content:center;gap:1rem;flex-wrap:wrap'>
    <div class='badge badge-blue'>🔍 Smart routing</div>
    <div class='badge badge-purple'>📄 RAG from PDF</div>
    <div class='badge badge-green'>🌐 Live web research</div>
    <div class='badge badge-orange'>✍️ Parallel section writing</div>
  </div>
</div>
""", unsafe_allow_html=True)
