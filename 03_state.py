"""
03_state.py - The shared state dict and the friendly error type.

WHAT THIS FILE DOES
    1. Describes the ONE dictionary ("state") that all 6 agents share.
       Each agent reads what it needs from the state and returns a small
       dict of new values. LangGraph merges those values into the state.
    2. Defines FriendlyError, an exception whose message is safe and
       helpful to show to a user (e.g. "ffmpeg is not installed ...").

WHERE IT FITS IN THE FLOW
    10_graph.py builds the graph with AccentState. Every agent file
    (04 to 09) reads and writes these keys.

READ NEXT: 04_video_agent.py
"""

from typing import TypedDict


class AccentState(TypedDict, total=False):
    """
    The shared state. `total=False` means no key is required: keys appear
    as the agents fill them in. LangGraph only accepts keys listed here.
    """

    # --- input (set by 11_cli.py or 12_app.py) ---
    source: str             # a URL or a path to a local video/audio file
    work_dir: str           # folder for this run's downloaded and extracted files

    # --- 04_video_agent.py ---
    title: str              # video title (or file name)
    audio_path: str         # path to the 16 kHz mono WAV file
    video_seconds: float    # length of the original video, if known
    audio_seconds: float    # length of the WAV we actually analyse (max 5 min)

    # --- 05_transcribe_agent.py ---
    transcript: str         # the full text
    segments: list          # [{"start": 0.0, "end": 3.2, "text": "..."}, ...]
    language: str           # language Whisper detected, e.g. "en"
    language_prob: float    # how sure Whisper is about that language (0-1)
    speech_seconds: float   # total seconds that contain speech
    force_english: bool     # set by the critic to re-run Whisper in English mode

    # --- 06_linguistic_agent.py ---
    linguistic: dict        # {"likely_accent", "confidence", "clues", "available"}
        # {
        #     "likely_accent": "american",
        #     "confidence": 0.74,
        #     "clues": [
        #         "rhotic speech",
        #         "american vocabulary"
        #     ]
        # } Qwen via Ollama

    # --- 07_accent_agent.py ---
    accent_scores: dict     # {"us": 0.61, "england": 0.12, ...} averaged over chunks
    accent_top: str         # best label, e.g. "us"
    accent_confidence: float  # score of the best label (0-1)
    chunk_agreement: float  # share of chunks whose own top label equals accent_top
    chunks_used: int        # how many audio chunks were scored
    small_chunks: bool      # set by the critic to re-run with smaller chunks

    # --- 08_critic_agent.py ---
    retry_step: str         # "transcribe", "accent" or "" (no retry)
    retries: dict           # {"transcribe": 0, "accent": 0}
    verdict: str            # "ok" or "flagged"

    # --- 09_report_agent.py ---
    report: dict            # the final report (see 09_report_agent.py)

    # --- bookkeeping (filled by 10_graph.py and any agent) ---
    warnings: list          # human-readable warnings collected along the way
    steps: dict             # per-step status/duration/output, for the progress UI
    error: str              # set when a step fails; the graph then stops


class FriendlyError(Exception):
    """
    An error with a message written for humans.

    Agents raise it for problems the user can fix (no ffmpeg, bad URL,
    Ollama not running, no speech). 10_graph.py catches it and shows the
    message as-is, without a scary traceback (the traceback still goes
    into the log file).
    """
