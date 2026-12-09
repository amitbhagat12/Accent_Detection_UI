"""
tests/conftest.py - Shared fake data for the tests.

pytest loads this file automatically. Functions marked @pytest.fixture can
be used by any test just by naming them as an argument.

Nothing here touches the internet, Whisper, SpeechBrain or Ollama: the
heavy parts are replaced with small fake functions ("monkeypatching").
"""

import importlib
import shutil

import numpy as np
import pytest
import soundfile as sf

config = importlib.import_module("01_config")

# Use this on tests that need the real ffmpeg program.
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


@pytest.fixture(autouse=True)
def temp_folders(tmp_path, monkeypatch):
    """Send logs/ and work/ into a temporary folder so tests leave no files behind."""
    monkeypatch.setattr(config, "LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(config, "WORK_DIR", str(tmp_path / "work"))


@pytest.fixture
def fake_wav(tmp_path):
    """A 30-second 16 kHz WAV file of quiet noise, standing in for a real video."""
    path = tmp_path / "fake.wav"
    rng = np.random.default_rng(0)  # fixed seed = same "random" data every time
    sf.write(path, (rng.standard_normal(16000 * 30) * 0.05).astype("float32"), 16000)
    return str(path)


FAKE_SEGMENTS = [
    {"start": 0.0, "end": 9.5, "text": "G'day mate, I reckon we should grab some brekkie."},
    {"start": 10.0, "end": 19.0, "text": "Then we'll head down to the servo in the ute."},
    {"start": 20.0, "end": 29.0, "text": "No worries, it'll be a ripper of a day."},
]


def fake_scores(top="australia", top_score=0.7):
    """A fake SpeechBrain answer: `top` gets top_score, the rest share what's left."""
    others = [label for label in config.ACCENT_NAMES if label != top]
    rest = (1 - top_score) / len(others)
    return {top: top_score, **{label: rest for label in others}}


@pytest.fixture
def fake_models(monkeypatch):
    """Replace Whisper, SpeechBrain and Ollama with instant fakes."""
    transcribe_agent = importlib.import_module("05_transcribe_agent")
    linguistic_agent = importlib.import_module("06_linguistic_agent")
    accent_agent = importlib.import_module("07_accent_agent")

    monkeypatch.setattr(transcribe_agent, "transcribe",
                        lambda audio, force_english=False: (FAKE_SEGMENTS, "en", 0.98))
    monkeypatch.setattr(accent_agent, "load_classifier", lambda: "fake classifier")
    monkeypatch.setattr(accent_agent, "classify_chunk", lambda clf, samples: fake_scores())

    def fake_ollama(prompt, want_json=True):
        if want_json:
            return {"likely_accent": "australia", "confidence": 0.8,
                    "clues": [{"text": "G'day mate", "suggests": "australia", "why": "Australian greeting"}]}
        return "The speaker sounds Australian. (fake explanation)"

    monkeypatch.setattr(linguistic_agent, "ask_ollama", fake_ollama)
