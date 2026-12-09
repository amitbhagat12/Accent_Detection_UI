"""
06_linguistic_agent.py - Agent 3 of 6: Linguistic Analysis Agent.

WHAT THIS FILE DOES
    Sends the transcript to a local LLM (Qwen 2.5 7B running in Ollama)
    and asks: "which words, spellings or phrases hint at an accent?"
    For example "lorry", "reckon", "do the needful", "eh?".

    It also contains ask_ollama(), the tiny helper that talks to Ollama.
    09_report_agent.py reuses it to write the plain-English explanation.

    Note: text clues are WEAK evidence. Whisper writes what it heard in
    its own spelling, so this agent mostly sees vocabulary and phrasing.
    The audio model (07) is the main evidence; this agent adds support.

WHERE IT FITS IN THE FLOW
    video -> transcribe -> [linguistic] -> accent -> critic -> report
    Reads:  transcript
    Writes: linguistic = {"available", "likely_accent", "confidence", "clues"}

    If Ollama is not running, the agent does NOT stop the run. It records
    a friendly warning and the report is built from the audio alone.

READ NEXT: 07_accent_agent.py
"""

import importlib
import json
import logging
import urllib.error
import urllib.request

config = importlib.import_module("01_config")
FriendlyError = importlib.import_module("03_state").FriendlyError

log = logging.getLogger("06_linguistic_agent")

MAX_TRANSCRIPT_CHARS = 6000  # keep the prompt short so a CPU model answers in time


def ask_ollama(prompt, want_json=True):
    """
    Send one prompt to the local Ollama server and return its answer.

    Inputs:  prompt (string); want_json=True asks Ollama to reply in JSON.
    Output:  a dict (if want_json) or a string.
    Why:     we talk to Ollama's HTTP API with Python's built-in urllib, so
             no extra package is needed. Raises FriendlyError if Ollama is
             not running or the model is not pulled.
    """
    body = {
        "model": config.OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,                 # one complete answer, not word-by-word
        "options": {"temperature": 0.2},  # low temperature = less random answers
    }
    if want_json:
        body["format"] = "json"          # Ollama forces the reply to be valid JSON
    request = urllib.request.Request(
        config.OLLAMA_URL + "/api/chat",
        data=json.dumps(body).encode("utf-8"),  # the HTTP body must be bytes
        headers={"Content-Type": "application/json"},
    )
    log.debug("Ollama prompt (%d chars): %s", len(prompt), prompt[:2000])
    try:
        with urllib.request.urlopen(request, timeout=config.OLLAMA_TIMEOUT) as response:
            answer = json.loads(response.read())["message"]["content"]
    except urllib.error.HTTPError as exc:  # Ollama is running but said "no"
        detail = exc.read().decode("utf-8", "replace")
        log.error("Ollama HTTP %s: %s", exc.code, detail)
        if "not found" in detail:
            raise FriendlyError(f"The Ollama model '{config.OLLAMA_MODEL}' is not downloaded. "
                                f"Run: ollama pull {config.OLLAMA_MODEL}")
        raise FriendlyError(f"Ollama returned an error: {detail[:200]}")
    except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:  # nothing listening
        log.error("Could not reach Ollama at %s: %s", config.OLLAMA_URL, exc)
        reason = getattr(exc, "reason", exc)
        raise FriendlyError(
            f"Ollama is not running at {config.OLLAMA_URL} ({reason}). Start the Ollama "
            "app or run 'ollama serve', then try again."
        )
    log.debug("Ollama answer: %s", answer[:2000])
    return json.loads(answer) if want_json else answer.strip()


def build_prompt(transcript):
    """
    Inputs:  transcript text.  Output: the prompt string for Qwen.
    Why:     we list the exact accent labels so the answer matches the labels
             the audio model uses, and we ask for a fixed JSON shape.
    """
    labels = ", ".join(config.ACCENT_NAMES)  # joining a dict joins its keys
    return f"""You are a linguist. Read this English transcript and look for clues about the
speaker's English accent or regional variety: vocabulary (e.g. "lorry" vs "truck"),
spelling, idioms and phrasing (e.g. "do the needful", "reckon", "eh").
Only use real evidence from the text. If there are no clear clues, say "unknown".

Reply with JSON only, in exactly this shape:
{{"likely_accent": "<one of: {labels}, unknown>",
  "confidence": <number from 0 to 1>,
  "clues": [{{"text": "<word or phrase from the transcript>", "suggests": "<label>", "why": "<short reason>"}}]}}

Transcript:
\"\"\"{transcript[:MAX_TRANSCRIPT_CHARS]}\"\"\""""


def clean_answer(answer):
    """
    Make sure the LLM's answer has the shape we expect.

    Inputs:  the dict Qwen returned.  Output: a tidy dict.
    Why:     LLMs sometimes return odd values (a label we don't know, a
             confidence of 80 instead of 0.8). We fix or drop them here so
             later agents never crash on bad data.
    """
    likely = str(answer.get("likely_accent", "unknown")).lower().strip()
    if likely not in config.ACCENT_NAMES:
        likely = "unknown"
    try:
        confidence = float(answer.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence > 1:           # "80" probably meant 80%
        confidence = confidence / 100
    confidence = max(0.0, min(confidence, 1.0))  # clamp to the 0..1 range
    clues = [c for c in answer.get("clues", []) if isinstance(c, dict) and c.get("text")][:8]
    return {"available": True, "likely_accent": likely, "confidence": round(confidence, 2), "clues": clues}


def run(state):
    """
    The agent itself.

    Inputs:  state with transcript.
    Output:  dict with "linguistic" (and "warnings" if Ollama failed).
    Why:     adds a second, independent opinion (text) next to the audio model.
    """
    try:
        answer = ask_ollama(build_prompt(state["transcript"]))
        result = clean_answer(answer)
    except FriendlyError as exc:
        # Not fatal: we can still give an audio-only answer.
        log.warning("Linguistic analysis skipped: %s", exc)
        result = {"available": False, "likely_accent": "unknown", "confidence": 0.0,
                  "clues": [], "note": str(exc)}
        return {"linguistic": result,
                "warnings": list(state.get("warnings", [])) + [f"Text analysis skipped: {exc}"]}
    except (ValueError, AttributeError) as exc:  # the reply was not usable JSON
        log.exception("Could not understand the LLM answer")
        result = {"available": False, "likely_accent": "unknown", "confidence": 0.0,
                  "clues": [], "note": f"Could not read the LLM answer: {exc}"}

    log.info("Text clues point to '%s' (confidence %.2f, %d clues)",
             result["likely_accent"], result["confidence"], len(result["clues"]))
    return {"linguistic": result}
