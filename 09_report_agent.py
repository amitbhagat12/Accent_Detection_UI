"""
09_report_agent.py - Agent 6 of 6: Reporting Agent.

WHAT THIS FILE DOES
    Combines everything into the final report:
      - detected accent and confidence
      - evidence (audio, text clues, amount of speech)
      - top alternatives
      - a plain-English explanation (written by Qwen; if Ollama is not
        running, we build a simple one from a template instead)
      - any warnings from the critic
    It also has format_report(), which turns the report into neat text
    for the terminal.

WHERE IT FITS IN THE FLOW
    video -> transcribe -> linguistic -> accent -> critic -> [report]
    Reads:  everything.  Writes: report

READ NEXT: 10_graph.py
"""

import importlib
import logging

config = importlib.import_module("01_config")
FriendlyError = importlib.import_module("03_state").FriendlyError
linguistic_agent = importlib.import_module("06_linguistic_agent")  # for ask_ollama()

log = logging.getLogger("09_report_agent")


def confidence_label(score):
    """Inputs: 0-1 score. Output: "High", "Medium" or "Low". Why: easier to read than 0.47."""
    if score >= 0.6:
        return "High"
    if score >= config.LOW_CONFIDENCE:
        return "Medium"
    return "Low"


def build_evidence(state):
    """
    Inputs:  the state.  Output: list of short evidence sentences.
    Why:     the report should say WHY it chose this accent, not just what.
    """
    top = config.ACCENT_NAMES.get(state["accent_top"], state["accent_top"])
    evidence = [
        f"Audio model: {top} scored {state['accent_confidence']:.0%} on average over "
        f"{state['chunks_used']} audio chunks; {state['chunk_agreement']:.0%} of chunks picked it first.",
        f"Speech analysed: {state.get('speech_seconds', 0):.0f} seconds "
        f"(Whisper language: {state.get('language')}, p={state.get('language_prob', 0):.2f}).",
    ]
    text = state.get("linguistic", {})
    if text.get("available"):
        for clue in text.get("clues", [])[:5]:
            suggests = config.ACCENT_NAMES.get(str(clue.get("suggests", "")).lower(), clue.get("suggests", "?"))
            evidence.append(f"Text clue: \"{clue['text']}\" suggests {suggests} ({clue.get('why', '')}).")
        if not text.get("clues"):
            evidence.append("Text: no clear accent clues in the words used.")
    return evidence


def build_alternatives(state, count=3):
    """
    Inputs:  the state.  Output: [{"accent": "Canadian", "score": 0.12}, ...]
    Why:     accents overlap (e.g. American vs Canadian); showing runners-up is honest.
    """
    others = [(label, score) for label, score in state["accent_scores"].items() if label != state["accent_top"]]
    others.sort(key=lambda item: item[1], reverse=True)
    return [{"accent": config.ACCENT_NAMES.get(label, label), "score": round(score, 3)}
            for label, score in others[:count]]


def template_explanation(report):
    """
    Inputs:  the report dict.  Output: a short explanation string.
    Why:     a fallback so the report still has an explanation without Ollama.
    """
    alt = report["alternatives"][0]["accent"] if report["alternatives"] else "none"
    article = "an" if report["accent"][0] in "AEIOU" else "a"  # "an American", "a British"
    return (f"The speaker most likely has {article} {report['accent']} English accent. The audio model "
            f"gave it {report['confidence']:.0%} ({report['confidence_label'].lower()} confidence). "
            f"The closest alternative was {alt}. "
            + ("Please read the warnings below." if report["warnings"] else ""))


def llm_explanation(report, transcript):
    """
    Ask Qwen to explain the result in 3-4 plain sentences.

    Inputs:  the report dict and the transcript.  Output: explanation string.
    Why:     an LLM can tie the numbers and clues together in friendly language.
    """
    prompt = (
        "Write a short, plain-English explanation (3-4 sentences, no bullet points) of this "
        "accent detection result for a non-expert. Mention the confidence honestly and any warnings. "
        "Do not invent evidence.\n\n"
        f"Detected accent: {report['accent']} ({report['confidence']:.0%}, {report['confidence_label']})\n"
        f"Alternatives: {report['alternatives']}\n"
        f"Evidence: {report['evidence']}\n"
        f"Warnings: {report['warnings']}\n"
        f"Transcript excerpt: {transcript[:800]}"
    )
    return linguistic_agent.ask_ollama(prompt, want_json=False)


def run(state):
    """
    The agent itself.

    Inputs:  the full state.  Output: {"report": {...}}.
    Why:     one clean dict that the CLI and the Streamlit app can both display.
    """
    report = {
        "title": state.get("title", ""),
        "accent": config.ACCENT_NAMES.get(state["accent_top"], state["accent_top"]),
        "accent_label": state["accent_top"],
        "confidence": state["accent_confidence"],
        "confidence_label": confidence_label(state["accent_confidence"]),
        "evidence": build_evidence(state),
        "alternatives": build_alternatives(state),
        "warnings": list(dict.fromkeys(state.get("warnings", []))),  # dict.fromkeys drops duplicates, keeps order
        "verdict": state.get("verdict", "ok"),
        "transcript": state.get("transcript", ""),
    }

    # Only ask Ollama if it worked earlier (no point waiting for a timeout again).
    if state.get("linguistic", {}).get("available"):
        try:
            report["explanation"] = llm_explanation(report, state.get("transcript", ""))
            report["explanation_source"] = "Qwen 2.5 7B (local LLM)"
        except FriendlyError as exc:
            log.warning("LLM explanation failed, using template: %s", exc)
    if not report.get("explanation"):
        report["explanation"] = template_explanation(report)
        report["explanation_source"] = "template"

    log.info("Report: %s (%.2f, %s)", report["accent"], report["confidence"], report["confidence_label"])
    return {"report": report}


def format_report(report):
    """
    Turn the report dict into neat text for the terminal.

    Inputs:  the report dict.  Output: a multi-line string.
    Why:     11_cli.py prints this at the end of a run.
    """
    line = "=" * 60
    parts = [
        line,
        "  ACCENT REPORT" + (f": {report['title']}" if report.get("title") else ""),
        line,
        f"  Detected accent : {report['accent']}",
        f"  Confidence      : {report['confidence']:.0%} ({report['confidence_label']})",
        "",
        "  Top alternatives:",
    ]
    parts += [f"    - {a['accent']}: {a['score']:.0%}" for a in report["alternatives"]]
    parts += ["", "  Evidence:"]
    parts += [f"    - {e}" for e in report["evidence"]]
    parts += ["", "  Explanation:", f"    {report['explanation']}"]
    if report["warnings"]:
        parts += ["", "  Warnings:"]
        parts += [f"    ! {w}" for w in report["warnings"]]
    parts.append(line)
    return "\n".join(parts)
