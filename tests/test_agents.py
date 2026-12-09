"""
tests/test_agents.py - Tests for each agent on its own, using fake data.

Run with:  pytest -v
"""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest

from conftest import FAKE_SEGMENTS, fake_scores, needs_ffmpeg

config = importlib.import_module("01_config")
FriendlyError = importlib.import_module("03_state").FriendlyError
video_agent = importlib.import_module("04_video_agent")
transcribe_agent = importlib.import_module("05_transcribe_agent")
linguistic_agent = importlib.import_module("06_linguistic_agent")
accent_agent = importlib.import_module("07_accent_agent")
critic_agent = importlib.import_module("08_critic_agent")
report_agent = importlib.import_module("09_report_agent")


# ---------------- 04 Video agent ----------------

def test_is_url():
    assert video_agent.is_url("https://www.youtube.com/watch?v=abc")
    assert not video_agent.is_url("not a url")
    assert not video_agent.is_url("ftp://example.com/video.mp4")


def test_ytdlp_uses_windows_certificate_store(monkeypatch, tmp_path):
    class FakeYoutubeDL:
        def __init__(self, options):
            assert options["compat_opts"] == ["no-certifi"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def extract_info(self, url, download):
            return {"title": "test video"}

        def prepare_filename(self, info):
            return str(tmp_path / "source.webm")

    monkeypatch.setattr(video_agent.os, "name", "nt")
    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYoutubeDL))
    assert video_agent.download_with_ytdlp("https://www.youtube.com/watch?v=test", str(tmp_path)) == (
        str(tmp_path / "source.webm"),
        "test video",
    )


def test_load_model_uses_local_faster_whisper_folder(monkeypatch, tmp_path):
    model_dir = tmp_path / "faster-whisper"
    model_dir.mkdir()
    calls = {}

    class FakeWhisperModel:
        def __init__(self, model_path, **options):
            calls["model_path"] = model_path
            calls["options"] = options

    monkeypatch.setattr(config, "WHISPER_MODEL", str(model_dir))
    monkeypatch.setattr(transcribe_agent, "_model", None)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeWhisperModel))
    model = transcribe_agent.load_model()

    assert isinstance(model, FakeWhisperModel)
    assert calls["model_path"] == str(model_dir)
    assert calls["options"] == {"device": "cpu", "compute_type": config.WHISPER_COMPUTE_TYPE}


def test_load_model_does_not_download_missing_local_folder(monkeypatch, tmp_path):
    model_path = tmp_path / "missing-model"
    monkeypatch.setattr(config, "WHISPER_MODEL", str(model_path))
    monkeypatch.setattr(transcribe_agent, "_model", None)

    with pytest.raises(FriendlyError, match="Local faster-whisper model folder not found"):
        transcribe_agent.load_model()


def test_load_classifier_uses_local_accent_model(monkeypatch, tmp_path):
    model_dir = tmp_path / "accent-model"
    model_dir.mkdir()
    (model_dir / "hyperparams.yaml").touch()
    calls = {}

    class FakeEncoderClassifier:
        @staticmethod
        def from_hparams(**options):
            calls.update(options)
            return object()

    class FakeLocalStrategy:
        COPY = object()

    speechbrain = ModuleType("speechbrain")
    speechbrain.__path__ = []
    inference = ModuleType("speechbrain.inference")
    inference.__path__ = []
    classifiers = ModuleType("speechbrain.inference.classifiers")
    classifiers.EncoderClassifier = FakeEncoderClassifier
    utils = ModuleType("speechbrain.utils")
    utils.__path__ = []
    fetching = ModuleType("speechbrain.utils.fetching")
    fetching.LocalStrategy = FakeLocalStrategy

    monkeypatch.setitem(sys.modules, "speechbrain", speechbrain)
    monkeypatch.setitem(sys.modules, "speechbrain.inference", inference)
    monkeypatch.setitem(sys.modules, "speechbrain.inference.classifiers", classifiers)
    monkeypatch.setitem(sys.modules, "speechbrain.utils", utils)
    monkeypatch.setitem(sys.modules, "speechbrain.utils.fetching", fetching)
    monkeypatch.setattr(config, "ACCENT_MODEL_DIR", str(model_dir))
    monkeypatch.setattr(accent_agent, "_classifier", None)

    assert accent_agent.load_classifier() is not None
    assert calls["source"] == str(model_dir)
    assert calls["hparams_file"] == "hyperparams.yaml"
    assert calls["overrides"] == {"pretrained_path": str(model_dir)}


def test_bad_url_gives_friendly_error(tmp_path):
    with pytest.raises(FriendlyError, match="not a valid URL"):
        video_agent.run({"source": "hello world", "work_dir": str(tmp_path)})


def test_missing_ffmpeg_gives_friendly_error(monkeypatch, tmp_path):
    monkeypatch.setattr(video_agent.shutil, "which", lambda name: None)  # pretend ffmpeg is missing
    with pytest.raises(FriendlyError, match="ffmpeg is not installed"):
        video_agent.run({"source": "video.mp4", "work_dir": str(tmp_path)})


@needs_ffmpeg
def test_video_agent_makes_16k_wav(fake_wav, tmp_path):
    result = video_agent.run({"source": fake_wav, "work_dir": str(tmp_path / "work")})
    audio = video_agent.load_wav(result["audio_path"])
    assert abs(result["audio_seconds"] - 30) < 0.1
    assert len(audio) == 30 * config.SAMPLE_RATE


@needs_ffmpeg
def test_long_video_is_trimmed_with_warning(fake_wav, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAX_SECONDS", 10)  # pretend the limit is 10 s
    result = video_agent.run({"source": fake_wav, "work_dir": str(tmp_path / "work")})
    assert abs(result["audio_seconds"] - 10) < 0.1
    assert "Only the first" in result["warnings"][0]


# ---------------- 05 Transcribe agent ----------------

def test_transcribe_agent_with_fake_whisper(fake_wav, fake_models, tmp_path):
    result = transcribe_agent.run({"audio_path": fake_wav})
    assert "G'day mate" in result["transcript"]
    assert result["language"] == "en"
    assert result["speech_seconds"] == 27.5
    saved_lines = (tmp_path / "transcript.txt").read_text(encoding="utf-8").splitlines()
    assert len(saved_lines) == len(FAKE_SEGMENTS)
    assert saved_lines[0] == (
        "[00:00.00 - 00:09.50] G'day mate, I reckon we should grab some brekkie."
    )
    assert saved_lines[1].startswith("[00:10.00 - 00:19.00] Then we'll head down")


def test_no_speech_gives_friendly_error(fake_wav, monkeypatch):
    monkeypatch.setattr(transcribe_agent, "transcribe", lambda audio, force_english=False: ([], "en", 0.5))
    with pytest.raises(FriendlyError, match="No speech"):
        transcribe_agent.run({"audio_path": fake_wav})


# ---------------- 06 Linguistic agent ----------------

def test_linguistic_agent_with_fake_llm(fake_models):
    result = linguistic_agent.run({"transcript": "G'day mate"})["linguistic"]
    assert result["available"] and result["likely_accent"] == "australia"


def test_clean_answer_fixes_bad_llm_output():
    cleaned = linguistic_agent.clean_answer({"likely_accent": "Martian", "confidence": 80, "clues": ["oops"]})
    assert cleaned == {"available": True, "likely_accent": "unknown", "confidence": 0.8, "clues": []}


def test_ollama_not_running_is_a_warning_not_a_crash(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens on port 9
    result = linguistic_agent.run({"transcript": "hello", "warnings": []})
    assert result["linguistic"]["available"] is False
    assert "Ollama is not running" in result["warnings"][0]


# ---------------- 07 Accent agent ----------------

def test_pick_chunks_skips_silence():
    segments = [{"start": 0, "end": 10}, {"start": 30, "end": 40}]  # silence from 10 to 30 s
    assert accent_agent.pick_chunks(segments, 40, 10, 12) == [(0.0, 10.0), (30.0, 40.0)]


def test_pick_chunks_limits_and_spreads():
    segments = [{"start": 0, "end": 300}]
    chunks = accent_agent.pick_chunks(segments, 300, 10, 5)
    assert len(chunks) == 5
    assert chunks[0][0] == 0 and chunks[-1][1] == 300  # covers the start and the end


def test_average_scores():
    average, top, agreement = accent_agent.average_scores(
        [fake_scores("us", 0.6), fake_scores("us", 0.8), fake_scores("canada", 0.5)])
    assert top == "us"
    assert agreement == pytest.approx(2 / 3)
    assert list(average)[0] == "us"  # sorted best-first


def test_accent_agent_with_fake_model(fake_wav, fake_models, tmp_path):
    result = accent_agent.run({"audio_path": fake_wav, "segments": FAKE_SEGMENTS})
    assert result["accent_top"] == "australia"
    assert result["accent_confidence"] == pytest.approx(0.7)
    assert result["chunks_used"] == 3
    chunks = (tmp_path / "chunks.txt").read_text(encoding="utf-8")
    assert "Chunk 1 [0.00-10.00s]" in chunks
    assert "G'day mate" in chunks
    assert "Chunk 1 result: australia" in chunks


# ---------------- 08 Critic agent ----------------

GOOD_STATE = {"language": "en", "language_prob": 0.99, "speech_seconds": 60, "accent_top": "us",
              "accent_confidence": 0.7, "chunk_agreement": 0.9, "chunks_used": 6,
              "linguistic": {"likely_accent": "us", "confidence": 0.6}}


def test_critic_ok():
    assert critic_agent.review(GOOD_STATE) == ("", [])


def test_critic_retries_low_confidence_once():
    state = {**GOOD_STATE, "accent_confidence": 0.2}
    assert critic_agent.review(state)[0] == "accent"
    state["retries"] = {"accent": 1}  # already retried once -> flag instead
    retry, problems = critic_agent.review(state)
    assert retry == "" and "Low confidence" in problems[0]


def test_critic_retries_non_english_transcript():
    update = critic_agent.run({**GOOD_STATE, "language": "es", "language_prob": 0.6})
    assert update["retry_step"] == "transcribe" and update["force_english"] is True


def test_critic_flags_disagreement_and_little_speech():
    state = {**GOOD_STATE, "speech_seconds": 4, "linguistic": {"likely_accent": "england", "confidence": 0.8}}
    retry, problems = critic_agent.review(state)
    assert retry == "" and len(problems) == 2


# ---------------- 09 Report agent ----------------

def test_report_without_ollama_uses_template():
    state = {**GOOD_STATE, "accent_scores": fake_scores("us", 0.7), "linguistic": {"available": False},
             "warnings": ["a", "a"], "transcript": "hi"}
    report = report_agent.run(state)["report"]
    assert report["accent"] == "American"
    assert report["explanation_source"] == "template"
    assert report["warnings"] == ["a"]  # duplicates removed
    assert len(report["alternatives"]) == 3
    assert "Detected accent : American" in report_agent.format_report(report)
