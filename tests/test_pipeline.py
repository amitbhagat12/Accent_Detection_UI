"""
tests/test_pipeline.py - Run the whole LangGraph pipeline with fake models.

These tests check that the agents are wired together correctly: data flows
from step to step, the critic's retry works, and a failure stops the graph.
"""

import importlib

from conftest import fake_scores, needs_ffmpeg

graph = importlib.import_module("10_graph")
accent_agent = importlib.import_module("07_accent_agent")
cli = importlib.import_module("11_cli")


@needs_ffmpeg
def test_full_pipeline(fake_wav, fake_models):
    events = []  # collect progress events, like the UI would
    state = graph.run_pipeline(fake_wav, on_progress=lambda step, info: events.append((step, info["status"])))
    assert not state.get("error")
    assert state["report"]["accent"] == "Australian"
    assert state["report"]["explanation_source"] == "Qwen 2.5 7B (local LLM)"
    assert [s for s, status in events if status == "done"] == [
        "video", "transcribe", "linguistic", "accent", "critic", "report"]


@needs_ffmpeg
def test_critic_retry_loop(fake_wav, fake_models, monkeypatch):
    # Every chunk is unsure (25%), so the critic retries the accent step once, then flags it.
    monkeypatch.setattr(accent_agent, "classify_chunk", lambda clf, samples: fake_scores("us", 0.25))
    state = graph.run_pipeline(fake_wav)
    assert state["steps"]["accent"]["attempt"] == 2
    assert state["report"]["confidence_label"] == "Low"
    assert any("Low confidence" in w for w in state["report"]["warnings"])


def test_failure_stops_the_graph(fake_models):
    state = graph.run_pipeline("not a url")
    assert "not a valid URL" in state["error"]
    assert state["steps"]["video"]["status"] == "failed"
    assert state["steps"]["transcribe"]["status"] == "waiting"  # never ran
    assert "report" not in state


@needs_ffmpeg
def test_cli_prints_progress_report_and_log_path(fake_wav, fake_models, capsys):
    assert cli.main([fake_wav]) == 0
    printed = capsys.readouterr().out  # everything main() printed
    assert "[1/6] Downloading video and extracting audio... done" in printed
    assert "Detected accent : Australian" in printed
    assert "Log file:" in printed and "run_" in printed
