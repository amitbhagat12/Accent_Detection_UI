"""
05_transcribe_agent.py - Agent 2 of 6: Speech-to-Text Agent.

WHAT THIS FILE DOES
    Turns the WAV file into English text with faster-whisper (the "small"
    model, running on the CPU). It also records which language Whisper
    heard and how many seconds actually contain speech.

WHERE IT FITS IN THE FLOW
    video -> [transcribe] -> linguistic -> accent -> critic -> report
    Reads:  audio_path, force_english (set by the critic on a retry)
    Writes: transcript, segments, language, language_prob, speech_seconds
             and transcript.txt in the run's work directory

READ NEXT: 06_linguistic_agent.py
"""

import importlib
import logging
import os

config = importlib.import_module("01_config")
FriendlyError = importlib.import_module("03_state").FriendlyError
video_agent = importlib.import_module("04_video_agent")  # for load_wav()

log = logging.getLogger("05_transcribe_agent")

_model = None  # the Whisper model, loaded once and then reused (loading is slow)


def load_model():
    """
    Load the faster-whisper model the first time it is needed.

    Inputs:  none.  Output: a faster_whisper.WhisperModel.
    Why:     loading takes several seconds, so we keep it in the `_model`
             variable. A configured local model directory needs no Hub access.
    """
    global _model  # "global" lets this function change the module variable
    if _model is None:
        from faster_whisper import WhisperModel
        model_path = config.WHISPER_MODEL
        if os.path.isabs(model_path):
            model_path = os.path.abspath(model_path)
            if not os.path.isdir(model_path):
                raise FriendlyError(f"Local faster-whisper model folder not found: {model_path}")
        log.info("Loading Whisper model '%s'", model_path)
        _model = WhisperModel(model_path, device="cpu",
                              compute_type=config.WHISPER_COMPUTE_TYPE)
    return _model


def transcribe(audio, force_english=False):
    """
    Run Whisper on audio samples.

    Inputs:  audio - numpy float32 array at 16 kHz (NOT a file path; see
             load_wav() in 04_video_agent.py for why).
             force_english - True makes Whisper assume English instead of
             guessing the language.
    Output:  (segments, language, language_prob)
             segments = [{"start": 0.0, "end": 2.5, "text": "Hello"}, ...]
    Why:     kept separate from run() so the tests can replace it with a fake.
    """
    model = load_model()
    segment_iter, info = model.transcribe(
        audio,
        language="en" if force_english else None,  # None = let Whisper detect it
        vad_filter=True,   # VAD = "voice activity detection": skip silent parts
        beam_size=5,       # tries 5 candidate sentences and keeps the best
    )
    # segment_iter is lazy: the real work happens while we loop over it.
    segments = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
                for s in segment_iter]
    return segments, info.language, float(info.language_probability)


def _format_timestamp(seconds):
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes):02d}:{remainder:05.2f}"


def _save_transcript(segments, folder):
    path = os.path.join(folder, "transcript.txt")
    lines = [
        f"[{_format_timestamp(segment['start'])} - {_format_timestamp(segment['end'])}] "
        f"{segment['text'].strip()}"
        for segment in segments
        if segment["text"].strip()
    ]
    try:
        os.makedirs(folder, exist_ok=True)
        with open(path, "w", encoding="utf-8") as transcript_file:
            transcript_file.write("\n".join(lines) + "\n")
    except OSError as exc:
        log.exception("Could not save transcript to %s", path)
        raise FriendlyError(f"Could not save transcript to {path}: {exc}")
    log.info("Transcript saved to %s", path)


def run(state):
    """
    The agent itself.

    Inputs:  state with audio_path (and optional force_english).
    Output:  dict with transcript, segments, language, language_prob, speech_seconds.
    Why:     the linguistic agent needs the words, and the accent agent uses the
             segment times to pick parts of the audio that contain speech.
    """
    audio = video_agent.load_wav(state["audio_path"])
    force_english = state.get("force_english", False)
    log.info("Transcribing %.1f s of audio (force_english=%s)", len(audio) / config.SAMPLE_RATE, force_english)

    segments, language, language_prob = transcribe(audio, force_english)
    for s in segments:
        log.debug("%6.1f-%6.1f  %s", s["start"], s["end"], s["text"])

    text = " ".join(s["text"] for s in segments).strip()
    if not text:
        raise FriendlyError("No speech was found in this video. Try one where someone talks clearly.")

    work_dir = state.get("work_dir") or os.path.dirname(os.path.abspath(state["audio_path"]))
    _save_transcript(segments, work_dir)

    speech_seconds = sum(s["end"] - s["start"] for s in segments) # Only actual speaking time.
    log.info("Language=%s (p=%.2f), %d segments, %.1f s of speech, %d words",
             language, language_prob, len(segments), speech_seconds, len(text.split()))
    return {
        "transcript": text,
        "segments": segments,
        "language": language,
        "language_prob": language_prob,
        "speech_seconds": round(speech_seconds, 1),
    }
