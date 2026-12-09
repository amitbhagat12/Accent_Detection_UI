"""
08_critic_agent.py - Agent 5 of 6: Critic / Validation Agent.

WHAT THIS FILE DOES
    Looks at what the other agents produced and asks "does this make sense?"
      1. Is Whisper sure the speech is English?   No -> retry Whisper in English mode.
      2. Is there enough speech?                  No -> flag it.
      3. Is the accent confidence high enough?    No -> retry with smaller chunks, then flag.
      4. Do the audio and the text agree?         No -> flag it.
    Each step may be retried at most once (config.MAX_RETRIES_PER_STEP),
    so the graph can never loop forever.

    This file contains plain if/else rules, not an LLM, so its decisions
    are predictable and easy to test.

WHERE IT FITS IN THE FLOW
    video -> transcribe -> linguistic -> accent -> [critic] -> report
                 ^                          ^          |
                 |__________________________|__ retry _|
    Reads:  almost everything.
    Writes: retry_step ("transcribe", "accent" or ""), retries, verdict,
            warnings, and force_english / small_chunks for the retried step.
    10_graph.py reads retry_step to decide where to go next.

READ NEXT: 09_report_agent.py
"""

import importlib
import logging

config = importlib.import_module("01_config")

log = logging.getLogger("08_critic_agent")


def name(label):
    """Inputs: a label like "us". Output: a friendly name like "American"."""
    return config.ACCENT_NAMES.get(label, label)


def review(state):
    """
    Apply the rules.

    Inputs:  the state.
    Output:  (retry_step, problems)
             retry_step - "transcribe", "accent" or "" for no retry
             problems   - list of warning strings for the report
    Why:     kept apart from run() so the rules are easy to read and test.
    """
    retries = state.get("retries", {})
    can_retry = lambda step: retries.get(step, 0) < config.MAX_RETRIES_PER_STEP  # noqa: E731
    problems = []

    # Rule 1: is it English? Heavy accents sometimes make Whisper guess another
    # language, which ruins the transcript. A retry forces English.
    not_english = state.get("language") != "en" or state.get("language_prob", 0) < config.MIN_ENGLISH_PROB
    if not_english:
        if can_retry("transcribe") and not state.get("force_english"):
            return "transcribe", [f"Whisper detected '{state.get('language')}' "
                                  f"(p={state.get('language_prob', 0):.2f}); retrying in English mode."]
        problems.append("The speech may not be English, so the accent result may be wrong.")

    # Rule 2: enough speech?
    speech = state.get("speech_seconds", 0)
    if speech < config.MIN_SPEECH_SECONDS:
        problems.append(f"Only {speech:.0f} seconds of speech were found. "
                        f"At least {config.MIN_SPEECH_SECONDS} seconds gives a more reliable result.")

    # Rule 3: confident enough?
    confidence = state.get("accent_confidence", 0)
    if confidence < config.LOW_CONFIDENCE:
        if can_retry("accent"):
            return "accent", [f"Low accent confidence ({confidence:.0%}); retrying with smaller chunks."]
        problems.append(f"Low confidence ({confidence:.0%}): the speaker may have a mixed or "
                        "neutral accent, or one the model was not trained on.")
    if state.get("chunk_agreement", 1) < 0.5 and state.get("chunks_used", 0) > 1:
        problems.append(f"Only {state['chunk_agreement']:.0%} of the audio chunks agreed on the top accent.")

    # Rule 4: do audio and text agree? Only counts if the text model was fairly sure.
    text = state.get("linguistic", {})
    text_accent = text.get("likely_accent", "unknown")
    if (text_accent != "unknown" and text.get("confidence", 0) >= 0.5
            and text_accent != state.get("accent_top")):
        problems.append(f"Audio suggests {name(state.get('accent_top'))} but the words suggest "
                        f"{name(text_accent)}. The audio result is used, since word choice is weaker evidence.")

    return "", problems


def run(state):
    """
    The agent itself.

    Inputs:  the state.
    Output:  dict with retry_step, retries, verdict, warnings and, when
             retrying, the flag that changes how the retried step behaves.
    Why:     catches weak or contradictory results before they reach the report.
    """
    retry_step, problems = review(state)
    updates = {"warnings": list(state.get("warnings", [])) + problems, "retry_step": retry_step}

    if retry_step:
        retries = dict(state.get("retries", {}))  # copy, then change the copy
        retries[retry_step] = retries.get(retry_step, 0) + 1
        updates["retries"] = retries
        if retry_step == "transcribe":
            updates["force_english"] = True
        if retry_step == "accent":
            updates["small_chunks"] = True
        log.warning("Critic asks for a retry of '%s': %s", retry_step, problems[0])
        updates["verdict"] = "retrying"
    else:
        updates["verdict"] = "flagged" if problems else "ok"
        log.info("Critic verdict: %s (%d problems)", updates["verdict"], len(problems))
    for p in problems:
        log.info("Critic note: %s", p)
    return updates
