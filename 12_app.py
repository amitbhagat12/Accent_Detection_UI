"""
12_app.py - The Streamlit web app.

WHAT THIS FILE DOES
    Start it with:   streamlit run 12_app.py
    Then open the address it prints (usually http://localhost:8501).

    - Paste a URL or upload a video file.
    - Watch all 6 agents run live as colour-coded cards (waiting / running /
      done / failed) with duration, a short summary and a raw-output box.
    - Read the accent report: confidence ring, explanation, audio-model
      scores, the two independent opinions (audio vs. words), evidence,
      transcript, and download the log file.
    - The page starts empty; results appear only after a real run. An optional
      sidebar button previews the layout with clearly-labelled demo data.

    How Streamlit works, in one sentence: it runs this whole file from top
    to bottom every time you click something. So results we want to keep
    on screen are saved in st.session_state (a dict that survives re-runs).

WHERE IT FITS IN THE FLOW
    Browser -> 12_app.py -> 10_graph.run_pipeline() -> agents 04..09 -> report shown here.

READ NEXT: tests/ (to see how each part is tested with fake data), then README.md
"""

import importlib
import html
import json
import logging
import os
from datetime import datetime

import streamlit as st

config = importlib.import_module("01_config")
logger_setup = importlib.import_module("02_logger")

STEP_STYLE = {  # icon + accent colour for each agent card
    "video": ("🎬", "Video Processing Agent", "#6366f1"),
    "transcribe": ("📝", "Speech-to-Text Agent", "#0ea5e9"),
    "linguistic": ("🔤", "Linguistic Analysis Agent", "#a855f7"),
    "accent": ("🎧", "Accent Classification Agent", "#14b8a6"),
    "critic": ("🛡️", "Critic / Validation Agent", "#f59e0b"),
    "report": ("📊", "Reporting Agent", "#ec4899"),
}
BAR_COLORS = ["#6366f1", "#0ea5e9", "#a855f7", "#14b8a6", "#f59e0b"]
STATUS_TEXT = {"waiting": "Waiting", "running": "Running", "done": "Done", "failed": "Failed"}


def esc(value):
    """HTML-escape any value so transcript/LLM text can never break the page."""
    return html.escape(str(value))


def accent_name(label):
    """Model label ('us') -> friendly name ('American')."""
    label = str(label or "").lower()
    return config.ACCENT_NAMES.get(label, label.title() or "Unknown")


def collapse(markup):
    """Remove line breaks/indent so Streamlit never treats our HTML as a code block."""
    return "".join(line.strip() for line in markup.splitlines())


# ---------------------------------------------------------------------------
# Sample data (clearly labelled as made-up in the UI)
# ---------------------------------------------------------------------------
def sample_result():
    """Return a complete fake result so the whole layout can be previewed offline."""
    scores = {"us": 0.784, "canada": 0.112, "england": 0.041,
              "australia": 0.027, "ireland": 0.014, "indian": 0.008}
    steps = {
        "video": {"status": "done", "duration": 6.4, "attempt": 1,
                  "output": {"title": "Sample talk (demo data)", "audio_seconds": 204.0}},
        "transcribe": {"status": "done", "duration": 41.2, "attempt": 1,
                       "output": {"language": "en", "language_prob": 0.99,
                                  "speech_seconds": 186.0, "transcript": "(demo) ~87 words"}},
        "linguistic": {"status": "done", "duration": 9.8, "attempt": 1,
                       "output": {"linguistic": {"available": True, "likely_accent": "us",
                                                 "confidence": 0.72, "clues": [1, 2, 3, 4]}}},
        "accent": {"status": "done", "duration": 14.7, "attempt": 1,
                   "output": {"accent_scores": scores, "accent_top": "us",
                              "accent_confidence": 0.784, "chunk_agreement": 0.92,
                              "chunks_used": 12}},
        "critic": {"status": "done", "duration": 0.0, "attempt": 1,
                   "output": {"verdict": "ok", "retry_step": ""}},
        "report": {"status": "done", "duration": 5.3, "attempt": 1,
                   "output": {"report": {"accent": "American",
                                         "explanation_source": "Qwen 2.5 7B (local LLM)"}}},
    }
    transcript = ("(demo data) Hey folks, I gotta tell you, this talk is awesome. "
                  "We were all stuck in a rut until we tried something new...")
    report = {
        "title": "Sample talk (demo data)",
        "accent": "American", "accent_label": "us", "confidence": 0.784,
        "confidence_label": "High", "verdict": "ok", "transcript": transcript,
        "alternatives": [{"accent": "Canadian", "score": 0.112},
                         {"accent": "British (England)", "score": 0.041},
                         {"accent": "Australian", "score": 0.027}],
        "evidence": [
            "Audio model: American scored 78% on average over 12 audio chunks; 92% of chunks picked it first.",
            "Speech analysed: 186 seconds (Whisper language: en, p=0.99).",
            "Text clue: \"folks\" suggests American (common informal American address).",
            "Text clue: \"I gotta tell you\" suggests American (American contraction of 'got to').",
            "Text clue: \"awesome\" suggests American (typical American intensifier).",
            "Text clue: \"stuck in a rut\" suggests American (idiom frequent in US English).",
        ],
        "warnings": [],
        "explanation": ("The speaker most likely has an American English accent. The audio model scored "
                        "American at 78% and picked it first in 11 of 12 chunks, and the word choices "
                        "(\"folks\", \"I gotta tell you\", \"awesome\") point the same way. Canadian is the "
                        "closest alternative, which is common because the two accents sound very alike."),
        "explanation_source": "Qwen 2.5 7B (local LLM)",
    }
    state = {
        "title": report["title"], "transcript": transcript, "segments": [],
        "language": "en", "language_prob": 0.99, "speech_seconds": 186.0,
        "linguistic": {"available": True, "likely_accent": "us", "confidence": 0.72,
                       "clues": [{"text": "folks"}, {"text": "I gotta tell you"},
                                 {"text": "awesome"}, {"text": "stuck in a rut"}]},
        "accent_scores": scores, "accent_top": "us", "accent_confidence": 0.784,
        "chunk_agreement": 0.92, "chunks_used": 12, "verdict": "ok",
        "report": report, "steps": steps,
    }
    return {"state": state, "log_path": "", "summary_saved": False,
            "summary_error": None, "sample": True}


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
def apply_dashboard_style():
    """Inject the CSS for the whole dashboard (indigo/teal theme, dark sidebar)."""
    st.markdown(
        """
        <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: #ffffff !important; }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stMainBlockContainer"] { max-width: 1200px; padding-top: 2.2rem; padding-bottom: 4rem; }
        .stApp [data-testid="stMarkdownContainer"] p { color: #334155; }

        /* ---------- sidebar ---------- */
        [data-testid="stSidebar"] { background: #0f172a !important; }
        [data-testid="stSidebar"] *, [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: #e2e8f0 !important; }
        [data-testid="stSidebar"] code { background: #1e293b !important; color: #a5b4fc !important; }
        [data-testid="stSidebar"] hr { border-color: #334155 !important; margin: 1.6rem 0; }
        [data-testid="stSidebar"] button { background: #4f46e5 !important; border: 0 !important; border-radius: 8px !important; }
        [data-testid="stSidebar"] button:hover { background: #6366f1 !important; }
        [data-testid="stSidebar"] button * { color: #ffffff !important; }

        /* ---------- hero ---------- */
        .hero { background: linear-gradient(115deg, #4338ca 0%, #4f46e5 45%, #0d9488 100%);
            border-radius: 20px; padding: 1.9rem 2.2rem; margin-bottom: 1.4rem;
            box-shadow: 0 18px 40px -18px rgba(79, 70, 229, .55); }
        .stApp [data-testid="stMarkdownContainer"] .hero h1 { color: #fff !important; font-size: 2.2rem;
            font-weight: 800; margin: 0 0 .35rem; padding: 0; letter-spacing: -.02em; }
        .stApp [data-testid="stMarkdownContainer"] .hero p { color: #e0e7ff !important; font-size: 1.05rem; margin: 0 0 1rem; }
        .chip { display: inline-block; border: 1px solid rgba(255,255,255,.35); background: rgba(255,255,255,.14);
            color: #fff; border-radius: 999px; padding: .22rem .85rem; margin: 0 .5rem .3rem 0; font-size: .85rem; }

        /* ---------- inputs ---------- */
        [data-testid="stTextInput"] input, [data-testid="stFileUploader"] section {
            background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; color: #1e293b !important; }
        [data-testid="stTextInput"] input { color: #1e293b !important; -webkit-text-fill-color: #1e293b; }
        [data-testid="stTextInput"] input::placeholder { color: #64748b !important; -webkit-text-fill-color: #64748b; opacity: 1; }
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: #64748b !important; }
        [data-testid="stExpander"] [data-testid="stMarkdownContainer"] * { color: #1e293b; }
        [data-testid="stTextInput"] input:focus { border-color: #6366f1 !important; box-shadow: 0 0 0 1px #6366f1 !important; }
        [data-testid="stFileUploader"] section * { color: #475569 !important; }
        [data-testid="stFileUploader"] button { background: #fff !important; border: 1px solid #cbd5e1 !important; }
        [data-testid="stFileUploader"] button * { color: #1e293b !important; }
        [data-testid="stWidgetLabel"] * { color: #1e293b !important; }
        .stApp [data-testid="stBaseButton-primary"] { background: linear-gradient(90deg, #4f46e5, #0d9488);
            border: 0; border-radius: 9px; min-height: 2.8rem; font-weight: 600; }
        .stApp [data-testid="stBaseButton-primary"] * { color: #fff !important; }
        .stApp [data-testid="stBaseButton-primary"]:hover { filter: brightness(1.08); }
        .note { background: #eff6ff; color: #1e3a8a; border-radius: 10px; padding: 1rem 1.2rem; margin: 1rem 0 1.8rem; }
        .note.err { background: #fef2f2; color: #991b1b; }
        .note.warn { background: #fffbeb; color: #92400e; margin: .5rem 0; padding: .7rem 1rem; }

        /* ---------- section titles ---------- */
        .section { border-left: 5px solid #6366f1; padding-left: .7rem; margin: 1.8rem 0 1rem;
            font-size: 1.45rem; font-weight: 800; color: #0f172a; letter-spacing: -.01em; }

        /* ---------- agent cards ---------- */
        .card { background: #fff; border: 1px solid #e2e8f0; border-top: 4px solid var(--c);
            border-radius: 14px 14px 0 0; padding: .9rem 1.1rem 1rem; min-height: 9.6rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, .05); }
        .card-head { display: flex; justify-content: space-between; align-items: center; gap: .5rem; }
        .card-title { font-weight: 700; color: #0f172a; font-size: 1.02rem; }
        .card-step { color: #64748b; font-size: .82rem; margin: .1rem 0 .7rem; }
        .card-body { color: #1e293b; font-size: .92rem; line-height: 1.55; }
        .card-time { color: #94a3b8; font-size: .78rem; margin-top: .5rem; }
        .badge { border-radius: 999px; font-size: .75rem; font-weight: 700; padding: .12rem .7rem; white-space: nowrap; }
        .badge.waiting { background: #f1f5f9; color: #64748b; }
        .badge.running { background: #dbeafe; color: #1d4ed8; animation: pulse 1.2s infinite; }
        .badge.done { background: #d1fae5; color: #047857; }
        .badge.failed { background: #fee2e2; color: #b91c1c; }
        @keyframes pulse { 50% { opacity: .45; } }
        .ok { color: #047857; font-weight: 700; } .bad { color: #b45309; font-weight: 700; }
        [data-testid="stExpander"] { border: 1px solid #e2e8f0; border-radius: 0 0 12px 12px; margin-bottom: .8rem; background: #fff; }
        [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: #1e293b !important; }

        /* ---------- report ---------- */
        .report { display: flex; gap: 2rem; align-items: center; padding: 1.6rem 1.8rem; border-radius: 18px;
            border: 1px solid #bfdbfe; background: linear-gradient(135deg, #eef2ff 0%, #f0fdfa 100%); }
        .ring { flex: 0 0 150px; height: 150px; border-radius: 50%; display: grid; place-items: center;
            background: conic-gradient(var(--rc) calc(var(--p) * 1%), #e2e8f0 0); }
        .ring-in { width: 118px; height: 118px; border-radius: 50%; background: #fff; display: flex;
            flex-direction: column; align-items: center; justify-content: center; }
        .ring-in b { font-size: 1.7rem; color: #0f172a; } .ring-in span { font-size: .68rem; letter-spacing: .12em; color: #64748b; }
        .kicker { font-size: .74rem; font-weight: 800; letter-spacing: .14em; color: #4338ca; }
        .big { font-size: 2.6rem; font-weight: 800; color: #0f172a; line-height: 1.15; letter-spacing: -.02em; }
        .pill { display: inline-block; border-radius: 999px; padding: .2rem .8rem; margin: .5rem .4rem .6rem 0;
            font-size: .8rem; font-weight: 700; color: #fff; background: #059669; }
        .pill.medium { background: #d97706; } .pill.low { background: #dc2626; } .pill.dark { background: #475569; }
        .explain { color: #1e293b; line-height: 1.6; margin: .2rem 0; }
        .src { color: #94a3b8; font-size: .78rem; }

        .panel { background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 1.1rem 1.3rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, .05); height: 100%; }
        .panel h4 { margin: 0 0 .9rem; font-size: 1.05rem; color: #0f172a; }
        .bar-row { display: flex; justify-content: space-between; color: #1e293b; font-size: .92rem; }
        .track { background: #eef2f7; border-radius: 99px; height: 8px; margin: .3rem 0 .15rem; overflow: hidden; }
        .fill { height: 100%; border-radius: 99px; min-width: 6px; }
        .sub { color: #94a3b8; font-size: .76rem; margin-bottom: .8rem; }
        .opinion { display: flex; justify-content: space-between; align-items: center; padding: .55rem 0;
            border-bottom: 1px dashed #e2e8f0; }
        .opinion small { color: #64748b; display: block; } .opinion > span { color: #0f172a; font-weight: 700; } .opinion b { font-size: 1.05rem; color: #0f172a; }
        .agree { display: inline-block; background: #d1fae5; color: #047857; font-weight: 700; font-size: .82rem;
            border-radius: 999px; padding: .25rem .8rem; margin: .8rem 0; }
        .agree.no { background: #fef3c7; color: #92400e; }
        .clue { display: inline-block; background: #f5f3ff; border: 1px solid #ddd6fe; color: #6d28d9;
            border-radius: 8px; padding: .2rem .7rem; margin: 0 .4rem .4rem 0; font-size: .85rem; }
        .evi { border-left: 3px solid #14b8a6; background: #f8fafc; border-radius: 4px; padding: .6rem .9rem;
            margin: .55rem 0; color: #1e293b; font-size: .92rem; }
        .transcript-panel { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; color: #1e293b;
            max-height: 260px; line-height: 1.65; overflow-y: auto; padding: 1rem 1.1rem; white-space: pre-wrap; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(has_result):
    """Sidebar: model info, a short explanation and the sample-data button."""
    with st.sidebar:
        st.markdown(
            f"### ⚙️ System\n\n"
            f"**Speech-to-text:** Whisper `{os.path.basename(config.WHISPER_MODEL)}`  \n"
            f"**Accent model:** `{config.ACCENT_MODEL_ID}`  \n"
            f"**Local LLM:** Ollama `{config.OLLAMA_MODEL}`  \n"
            f"**Max length:** {config.MAX_SECONDS // 60} minutes"
        )
        st.divider()
        st.markdown(
            "### 🧭 How it works\n\n"
            "6 agents share one state in a LangGraph graph. The **Critic** checks the "
            "results and can send a step back for one retry."
        )
        st.divider()
        if st.button("✨ Preview layout with demo data", width="stretch"):
            st.session_state["result"] = sample_result()
            st.rerun()
        if has_result and st.button("🧹 Clear results", width="stretch"):
            st.session_state.pop("result", None)
            st.rerun()


# ---------------------------------------------------------------------------
# Agent cards
# ---------------------------------------------------------------------------
def step_summary(step, out):
    """Turn one agent's raw output into 2 short, readable HTML lines."""
    if not out:
        return ""
    if "error" in out:
        return f"<span class='bad'>{esc(out['error'])}</span>"
    if step == "video":
        return (f"<b>{esc(out.get('title', ''))}</b><br>"
                f"{out.get('audio_seconds', 0):.0f}s of 16 kHz mono audio extracted")
    if step == "transcribe":
        words = len(str(out.get("transcript", "")).split())
        return (f"Language <b>{esc(out.get('language', '?'))}</b> (p={out.get('language_prob', 0):.2f}) · "
                f"{out.get('speech_seconds', 0):.0f}s of speech<br>~{words} words transcribed")
    if step == "linguistic":
        ling = out.get("linguistic", {})
        if not ling.get("available"):
            return "Skipped (Ollama not available)"
        return (f"Text points to <b>{esc(accent_name(ling.get('likely_accent')))}</b> "
                f"({ling.get('confidence', 0):.0%})<br>{len(ling.get('clues', []))} word/phrase clues found")
    if step == "accent":
        return (f"Audio model: <b>{esc(accent_name(out.get('accent_top')))}</b> "
                f"{out.get('accent_confidence', 0):.0%}<br>"
                f"{out.get('chunks_used', 0)} chunks · {out.get('chunk_agreement', 0):.0%} agree")
    if step == "critic":
        ok = out.get("verdict") == "ok"
        retry = out.get("retry_step") or "none"
        return (f"Verdict: <span class='{'ok' if ok else 'bad'}'>{esc(str(out.get('verdict', '')).upper())}</span>"
                f"<br>Retry requested: {esc(retry)}")
    if step == "report":
        rep = out.get("report", {})
        return (f"Report ready: <b>{esc(rep.get('accent', ''))}</b><br>"
                f"Explanation by {esc(rep.get('explanation_source', ''))}")
    return ""


def draw_step(container, step, info):
    """
    Draw one agent's card (title, status badge, summary, timing, raw output).

    Inputs:  container - an st.empty() placeholder; step - step name;
             info - {"status", "duration", "output", "attempt"}
    Why:     used live (while running) and afterwards (after a re-run).
    """
    number = [name for name, _ in config.STEPS].index(step) + 1
    icon, title, color = STEP_STYLE[step]
    status = info.get("status", "waiting")
    retry = " · retry" if info.get("attempt", 0) > 1 else ""
    duration = f"⏱ {info['duration']}s" if info.get("duration") is not None else "&nbsp;"
    body = step_summary(step, info.get("output")) or ("Working…" if status == "running" else "Not started yet")
    with container.container():
        st.markdown(collapse(
            f"<div class='card' style='--c:{color}'>"
            f"<div class='card-head'><span class='card-title'>{icon} {esc(title)}</span>"
            f"<span class='badge {status}'>{STATUS_TEXT.get(status, status)}</span></div>"
            f"<div class='card-step'>Step {number}/6 · {esc(dict(config.STEPS)[step])}{retry}</div>"
            f"<div class='card-body'>{body}</div><div class='card-time'>{duration}</div></div>"),
            unsafe_allow_html=True)
        with st.expander("Raw agent output"):
            if info.get("output"):
                st.json(info["output"])
            else:
                st.caption("No output yet.")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def bar(label, score, color, sub=""):
    """One labelled percentage bar (HTML)."""
    pct = max(0, min(score, 1)) * 100
    return (f"<div class='bar-row'><span>{esc(label)}</span><span>{score:.0%}</span></div>"
            f"<div class='track'><div class='fill' style='width:{pct:.1f}%;background:{color}'></div></div>"
            f"<div class='sub'>{esc(sub) or '&nbsp;'}</div>")


def draw_report(state, sample=False):
    """
    Inputs:  the final state (with state["report"]).  Output: none.
    Why:     shows the verdict ring, explanation, scores, opinions and evidence.
    """
    report = state["report"]
    conf = report["confidence"]
    label = report.get("confidence_label", "")
    tone = {"High": "", "Medium": "medium", "Low": "low"}.get(label, "dark")
    ring = {"High": "#059669", "Medium": "#d97706", "Low": "#dc2626"}.get(label, "#6366f1")
    critic_ok = report.get("verdict", "ok") == "ok"

    st.markdown("<div class='section'>Accent report</div>", unsafe_allow_html=True)
    pills = (f"<span class='pill {tone}'>{esc(label)} confidence</span>"
             f"<span class='pill {'' if critic_ok else 'medium'}'>Critic: {'OK' if critic_ok else 'Flagged'}</span>")
    if sample:
        pills += f"<span class='pill dark'>{esc(report.get('title', 'Sample'))}</span>"
    st.markdown(collapse(
        f"<div class='report'><div class='ring' style='--p:{conf * 100:.0f};--rc:{ring}'>"
        f"<div class='ring-in'><b>{conf:.0%}</b><span>CONFIDENCE</span></div></div>"
        f"<div><div class='kicker'>DETECTED ACCENT</div><div class='big'>{esc(report['accent'])}</div>{pills}"
        f"<p class='explain'>{esc(report.get('explanation', ''))}</p>"
        f"<div class='src'>Explanation written by: {esc(report.get('explanation_source', ''))}</div></div></div>"),
        unsafe_allow_html=True)
    for warning in report.get("warnings", []):
        st.markdown(f"<div class='note warn'>⚠️ {esc(warning)}</div>", unsafe_allow_html=True)

    st.write("")
    c1, c2, c3 = st.columns(3, gap="medium")
    scores = sorted(state.get("accent_scores", {}).items(), key=lambda kv: kv[1], reverse=True)
    with c1:
        rows = "".join(
            bar(accent_name(k), v, BAR_COLORS[i % 5],
                f"first in {state.get('chunk_agreement', 0):.0%} of chunks" if k == state.get("accent_top") else "")
            for i, (k, v) in enumerate(scores[:5]))
        st.markdown(f"<div class='panel'><h4>🎧 Audio model scores</h4>{rows}</div>", unsafe_allow_html=True)
    with c2:
        ling = state.get("linguistic", {})
        top = state.get("accent_top")
        opinions = (f"<div class='opinion'><div><small>Accent Classification Agent (audio)</small>"
                    f"<b>{esc(accent_name(top))}</b></div><span>{state.get('accent_confidence', 0):.0%}</span></div>")
        extra = ""
        if ling.get("available"):
            opinions += (f"<div class='opinion'><div><small>Linguistic Analysis Agent (words)</small>"
                         f"<b>{esc(accent_name(ling.get('likely_accent')))}</b></div>"
                         f"<span>{ling.get('confidence', 0):.0%}</span></div>")
            same = str(ling.get("likely_accent", "")).lower() == top
            extra = (f"<span class='agree {'' if same else 'no'}'>"
                     f"{'✓ Both agents agree' if same else '≠ Agents disagree'}</span>")
            clues = [c.get("text", "") for c in ling.get("clues", []) if isinstance(c, dict)]
            if clues:
                extra += ("<h4>🔤 Word clues</h4>" + "".join(f"<span class='clue'>“{esc(c)}”</span>" for c in clues))
        else:
            opinions += "<div class='sub' style='margin-top:.8rem'>Word analysis was skipped (Ollama unavailable).</div>"
        st.markdown(f"<div class='panel'><h4>⚖️ Two independent opinions</h4>{opinions}{extra}</div>",
                    unsafe_allow_html=True)
    with c3:
        rows = "".join(bar(a["accent"], a["score"], BAR_COLORS[(i + 1) % 5])
                       for i, a in enumerate(report.get("alternatives", [])))
        st.markdown(f"<div class='panel'><h4>🥈 Top alternatives</h4>{rows}</div>", unsafe_allow_html=True)

    st.markdown("<div class='section'>Evidence</div>", unsafe_allow_html=True)
    st.markdown("".join(f"<div class='evi'>{esc(e)}</div>" for e in report.get("evidence", [])),
                unsafe_allow_html=True)
    draw_transcript(state, report)


def draw_transcript(state, report):
    """Full transcript (and timestamped segments) in an expander."""
    transcript = report.get("transcript") or state.get("transcript", "")
    if not transcript:
        return
    with st.expander("📜 Full transcript"):
        st.caption(f"Language: {str(state.get('language') or 'not detected').upper()} · "
                   f"Speech detected: {state.get('speech_seconds', 0):.1f} sec")
        st.markdown(f"<div class='transcript-panel'>{esc(transcript)}</div>", unsafe_allow_html=True)
        for segment in state.get("segments", []):
            st.markdown(f"`{segment.get('start', 0):05.2f}s – {segment.get('end', 0):05.2f}s` "
                        f"&nbsp; {segment.get('text', '')}")


def save_upload(uploaded_file):
    """
    Inputs:  a Streamlit UploadedFile.  Output: path where we saved it.
    Why:     ffmpeg needs a real file on disk, not an in-memory upload.
    """
    folder = os.path.join(config.WORK_DIR, "uploads")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, os.path.basename(uploaded_file.name))
    with open(path, "wb") as out:
        out.write(uploaded_file.getbuffer())
    return path


def append_important_result(source, report):
    """Append the source, title, and top three accent scores to the results file."""
    alternatives = report.get("alternatives", [])
    top_accents = [{"accent": report["accent"], "score": report["confidence"]}]
    top_accents.extend(alternatives[:2])
    title = " ".join(str(report.get("title") or "Unknown").split())
    source = " ".join(str(source).split())

    lines = [
        "=" * 60,
        f"Date: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"Video title: {title}",
        f"YouTube link / source: {source}",
        "Top 3 accents:",
    ]
    lines.extend(
        f"  {index}. {item['accent']}: {item['score']:.1%}"
        for index, item in enumerate(top_accents, start=1)
    )
    lines.append("")

    result_folder = os.path.dirname(config.RESULTS_FILE)
    if result_folder:
        os.makedirs(result_folder, exist_ok=True)
    with open(config.RESULTS_FILE, "a", encoding="utf-8") as results_file:
        results_file.write("\n".join(lines) + "\n")


def build_report_text(saved):
    """
    Inputs:  the saved result dict (state, source, created).  Output: Markdown text.
    Why:     one downloadable file with everything: title, link, accent, scores,
             both opinions, evidence, warnings and the full transcript.
    """
    state, report = saved["state"], saved["state"]["report"]
    ling = state.get("linguistic", {})
    lines = [
        f"# Accent Report: {report.get('title') or 'Untitled'}",
        "",
        f"- **Video title:** {report.get('title') or 'Unknown'}",
        f"- **Video link / source:** {saved.get('source') or 'Unknown'}",
        f"- **Generated:** {saved.get('created', '')}",
        f"- **Audio analysed:** {state.get('audio_seconds', 0):.0f} s "
        f"(speech: {state.get('speech_seconds', 0):.0f} s, language: {state.get('language', '?')})",
        f"- **Models:** Whisper `{os.path.basename(config.WHISPER_MODEL)}`, "
        f"`{config.ACCENT_MODEL_ID}`, Ollama `{config.OLLAMA_MODEL}`",
        "",
        "## Result",
        "",
        f"**Detected accent:** {report['accent']}  ",
        f"**Confidence:** {report['confidence']:.0%} ({report.get('confidence_label', '')})  ",
        f"**Critic verdict:** {report.get('verdict', 'ok')}",
        "",
        "## Explanation",
        "",
        report.get("explanation", ""),
        "",
        f"_Explanation written by: {report.get('explanation_source', '')}_",
        "",
        "## Audio model scores",
        "",
    ]
    for label, score in sorted(state.get("accent_scores", {}).items(), key=lambda kv: kv[1], reverse=True):
        lines.append(f"- {accent_name(label)}: {score:.1%}")
    lines += ["", "## Two independent opinions", "",
              f"- Audio (Accent Classification Agent): {accent_name(state.get('accent_top'))} "
              f"({state.get('accent_confidence', 0):.0%}), "
              f"{state.get('chunk_agreement', 0):.0%} of {state.get('chunks_used', 0)} chunks agree"]
    if ling.get("available"):
        lines.append(f"- Words (Linguistic Analysis Agent): {accent_name(ling.get('likely_accent'))} "
                     f"({ling.get('confidence', 0):.0%})")
    else:
        lines.append("- Words (Linguistic Analysis Agent): skipped (Ollama unavailable)")
    lines += ["", "## Top alternatives", ""]
    lines += [f"- {a['accent']}: {a['score']:.1%}" for a in report.get("alternatives", [])]
    lines += ["", "## Evidence", ""]
    lines += [f"- {e}" for e in report.get("evidence", [])]
    if report.get("warnings"):
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in report["warnings"]]
    lines += ["", "## Pipeline timing", ""]
    for name, _ in config.STEPS:
        info = state.get("steps", {}).get(name, {})
        lines.append(f"- {STEP_STYLE[name][1]}: {info.get('status', 'n/a')}"
                     + (f" ({info['duration']}s)" if info.get("duration") is not None else ""))
    lines += ["", "## Full transcript", "", report.get("transcript") or state.get("transcript", "") or "(none)", ""]
    return "\n".join(lines)


def draw_downloads(saved):
    """Report download buttons (Markdown for reading, JSON for other tools)."""
    report = saved["state"]["report"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    st.markdown("<div class='section'>Download</div>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3, gap="medium")
    col1.download_button("📄 Download report (.md)", build_report_text(saved),
                         file_name=f"accent_report_{stamp}.md", mime="text/markdown",
                         width="stretch")
    payload = {"title": report.get("title"), "source": saved.get("source"),
               "created": saved.get("created"), "report": report,
               "accent_scores": saved["state"].get("accent_scores"),
               "linguistic": saved["state"].get("linguistic"),
               "language": saved["state"].get("language"),
               "segments": saved["state"].get("segments")}
    col2.download_button("🧾 Download data (.json)", json.dumps(payload, indent=2, default=str),
                         file_name=f"accent_report_{stamp}.json", mime="application/json",
                         width="stretch")
    log_path = saved.get("log_path")
    if log_path and os.path.exists(log_path):
        with open(log_path, "rb") as fh:
            col3.download_button("🗂️ Download log file", fh.read(),
                                 file_name=os.path.basename(log_path), width="stretch")


def main():
    """
    Inputs: none.  Output: none.
    Why:    builds the page. Streamlit calls this on every interaction.
    """
    st.set_page_config(page_title="Multi-Agent Accent Detector", page_icon="🗣️", layout="wide")
    apply_dashboard_style()

    render_sidebar(has_result="result" in st.session_state)

    chips = "".join(f"<span class='chip'>{c}</span>" for c in
                    ("LangGraph", "faster-whisper", "SpeechBrain ECAPA", f"Ollama · {esc(config.OLLAMA_MODEL)}",
                     "Runs 100% locally"))
    st.markdown(collapse(
        "<div class='hero'><h1>🗣️ Multi-Agent Accent Detector</h1>"
        "<p>Paste a video link and six AI agents work together to find out which English accent the speaker has.</p>"
        f"{chips}</div>"), unsafe_allow_html=True)

    tab_detect, tab_eval = st.tabs(["🎙️ Detect accent", "📈 Evaluation"])
    with tab_detect:
        detect_tab()
    with tab_eval:
        importlib.import_module("evaluation.ui").render()


def detect_tab():
    """The detection tab: inputs, live agent pipeline and the report."""
    source_col, upload_col = st.columns([1.2, 1], gap="large")
    url = source_col.text_input("🔗 Video URL", placeholder="YouTube, Loom or a direct .mp4 link")
    uploaded = upload_col.file_uploader("📁 ...or upload a video/audio file",
                                        type=["mp4", "mov", "webm", "mkv", "m4a", "mp3", "wav"])
    btn_col, hint_col = st.columns([1, 3.2], gap="medium", vertical_alignment="center")
    start = btn_col.button("🚀 Detect accent", type="primary", width="stretch")
    hint_col.caption(f"Recommended: videos of {config.MAX_SECONDS // 60} minutes or less. "
                     f"Longer videos are cut to the first {config.MAX_SECONDS // 60} minutes.")

    saved = st.session_state.get("result")
    if saved and saved.get("sample"):
        st.markdown("<div class='note'>Showing a <b>sample result</b> with made-up data. "
                    "Paste a URL and click <i>Detect accent</i> for a real run.</div>", unsafe_allow_html=True)

    st.markdown("<div class='section'>Agent pipeline</div>", unsafe_allow_html=True)
    placeholders = {}
    names = [name for name, _ in config.STEPS]
    for row in (names[:3], names[3:]):
        for col, name in zip(st.columns(3, gap="medium"), row):
            with col:
                placeholders[name] = st.empty()
    for name in names:
        info = saved["state"].get("steps", {}).get(name, {}) if saved else {}
        draw_step(placeholders[name], name, info)

    if start:
        if not url.strip() and uploaded is None:
            st.error("Please paste a URL or upload a file first.")
            return
        source = url.strip() or save_upload(uploaded)
        log_path = logger_setup.setup_logging()
        for name in names:  # reset every card to "waiting"
            draw_step(placeholders[name], name, {"status": "waiting"})

        def on_progress(step, info):
            draw_step(placeholders[step], step, info)  # redraw this agent's card live

        with st.spinner("Working... loading the models can take a few minutes on the first run."):
            try:
                graph = importlib.import_module("10_graph")
                state = graph.run_pipeline(source, on_progress=on_progress)
            except Exception as exc:  # should be rare: the graph catches agent errors itself
                logging.getLogger("12_app").exception("Run crashed")
                state = {"error": f"Something went wrong: {exc}", "steps": {}}
        summary_saved, summary_error = False, None
        if not state.get("error") and state.get("report"):
            try:
                append_important_result(source, state["report"])
                summary_saved = True
            except OSError as exc:
                logging.getLogger("12_app").exception("Could not save important result")
                summary_error = f"Could not save results to {config.RESULTS_FILE}: {exc}"
        st.session_state["result"] = {"state": state, "log_path": log_path, "sample": False,
                                      "source": source, "created": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
                                      "summary_saved": summary_saved, "summary_error": summary_error}
        saved = st.session_state["result"]
        st.rerun()  # redraw the page cleanly with the final result (removes the sample banner)

    if saved:
        state = saved["state"]
        if state.get("error"):
            st.markdown(f"<div class='note err'>❌ {esc(state['error'])}</div>", unsafe_allow_html=True)
        if state.get("report"):
            draw_report(state, sample=saved.get("sample", False))
        if saved.get("summary_error"):
            st.error(saved["summary_error"])
        elif saved.get("summary_saved"):
            st.caption(f"Important results saved to: {config.RESULTS_FILE}")
        if state.get("report"):
            draw_downloads(saved)

main()
