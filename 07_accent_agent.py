"""
07_accent_agent.py - Agent 4 of 6: Accent Classification Agent.

WHAT THIS FILE DOES
    Listens to the audio with a pretrained SpeechBrain model
    ("Jzuluaga/accent-id-commonaccent_ecapa"), which knows 16 English
    accents. We cut the speech into ~10-second chunks, score each chunk,
    and average the scores. Averaging many chunks is more reliable than
    trusting one long clip.

WHERE IT FITS IN THE FLOW
    video -> transcribe -> linguistic -> [accent] -> critic -> report
    Reads:  audio_path, segments, small_chunks (set by the critic on a retry)
    Writes: accent_scores, accent_top, accent_confidence, chunk_agreement, chunks_used
            and chunks.txt in the run's work directory

READ NEXT: 08_critic_agent.py
"""

import importlib
import logging
import os

import numpy as np

config = importlib.import_module("01_config")
FriendlyError = importlib.import_module("03_state").FriendlyError
video_agent = importlib.import_module("04_video_agent")  # for load_wav()

log = logging.getLogger("07_accent_agent")

_classifier = None  # the SpeechBrain model, loaded once and reused


def load_classifier():
    """
    Load the SpeechBrain accent model the first time it is needed.

    Inputs:  none.  Output: a SpeechBrain EncoderClassifier.
    Why:     loading is slow, so we keep it in the `_classifier` variable.
    """
    global _classifier
    if _classifier is None:
        model_dir = config.ACCENT_MODEL_DIR
        hparams_path = os.path.join(model_dir, "hyperparams.yaml")
        if not os.path.isfile(hparams_path):
            raise FriendlyError(f"Local accent model config not found: {hparams_path}")

        from speechbrain.inference.classifiers import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        log.info("Loading local SpeechBrain model from %s", model_dir)
        _classifier = EncoderClassifier.from_hparams(
            source=model_dir,
            hparams_file="hyperparams.yaml",
            savedir=os.path.join(config.MODELS_DIR, "accent-id-commonaccent_ecapa"),
            overrides={"pretrained_path": model_dir},
            # COPY instead of the default SYMLINK: symlinks need admin rights on Windows.
            local_strategy=LocalStrategy.COPY,
            run_opts={"device": "cpu"},
        )
    return _classifier


def pick_chunks(segments, total_seconds, chunk_seconds, max_chunks):
    """
    Choose which parts of the audio to score.

    Inputs:  segments - Whisper's speech segments [{"start", "end", ...}]
             total_seconds - length of the audio
             chunk_seconds - size of each chunk (e.g. 10)
             max_chunks - the most chunks to return
    Output:  list of (start, end) times in seconds.
    Why:     scoring silence or music would confuse the model, so we keep
             only windows that are at least half speech, and spread the
             chosen ones over the whole recording.
    """
    windows = []
    start = 0.0
    while start + 2 <= total_seconds:  # ignore a final window shorter than 2 s
        end = min(start + chunk_seconds, total_seconds)
        # How many seconds of this window overlap with speech segments?
        speech = sum(max(0.0, min(end, s["end"]) - max(start, s["start"])) for s in segments)
        if speech >= 0.5 * (end - start):
            windows.append((round(start, 2), round(end, 2)))
        start += chunk_seconds

    if len(windows) > max_chunks:
        # Take evenly spaced windows, e.g. every 3rd one, so we cover the whole video.
        positions = np.linspace(0, len(windows) - 1, max_chunks).round().astype(int)
        windows = [windows[i] for i in positions]
    return windows


def classify_chunk(classifier, samples):
    """
    Score one chunk of audio.

    Inputs:  the loaded classifier, a numpy array of samples.
    Output:  dict {label: probability} that adds up to 1.
    Why:     kept small and separate so the tests can replace it with a fake.
    """
    import torch  # imported here so the tests don't need PyTorch

    wav = torch.from_numpy(samples).unsqueeze(0)  # shape [1, samples] = a "batch" of one
    with torch.no_grad():                          # no training, so skip gradient bookkeeping
        out_prob, _, _, _ = classifier.classify_batch(wav)
    scores = out_prob.squeeze(0).numpy().astype("float64")
    # This model outputs cosine similarities (-1 to 1), not probabilities. Scale
    # them up, then turn them into probabilities that add up to 1 (a "softmax").
    # Without the scale, all 16 accents come out close to 1/16 = 6%.
    scores = np.exp(config.ACCENT_SCORE_SCALE * (scores - scores.max()))
    scores = scores / scores.sum()
    labels = classifier.hparams.label_encoder.ind2lab  # {0: "us", 1: "england", ...}
    return {labels[i]: float(p) for i, p in enumerate(scores)}


def average_scores(chunk_scores):
    """
    Average a list of {label: prob} dicts.

    Inputs:  list of dicts from classify_chunk().
    Output:  (averaged dict sorted best-first, top label, agreement)
             agreement = share of chunks whose own best label is the top label.
    Why:     one chunk can be wrong; the average of many is steadier, and
             the agreement number tells the critic how consistent they were.
    """
    labels = chunk_scores[0].keys()
    average = {label: sum(c.get(label, 0.0) for c in chunk_scores) / len(chunk_scores) for label in labels}
    average = dict(sorted(average.items(), key=lambda item: item[1], reverse=True))  # best first
    top = next(iter(average))  # first key = best label
    votes = sum(1 for c in chunk_scores if max(c, key=c.get) == top)  # max(c, key=c.get) = best label of c
    return average, top, votes / len(chunk_scores)


def _write_chunk_log(path, content, mode="a"):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, mode, encoding="utf-8") as chunk_file:
            chunk_file.write(content)
    except OSError as exc:
        log.exception("Could not save chunk details to %s", path)
        raise FriendlyError(f"Could not save chunk details to {path}: {exc}")


def run(state):
    """
    The agent itself.

    Inputs:  state with audio_path and segments (and optional small_chunks).
    Output:  dict with accent_scores, accent_top, accent_confidence,
             chunk_agreement, chunks_used.
    Why:     this is the main evidence for the accent: how the person SOUNDS.
    """
    audio = video_agent.load_wav(state["audio_path"])
    total_seconds = len(audio) / config.SAMPLE_RATE

    if state.get("small_chunks"):  # the critic asked for a second look
        chunk_seconds, max_chunks = config.RETRY_CHUNK_SECONDS, config.RETRY_MAX_CHUNKS
    else:
        chunk_seconds, max_chunks = config.CHUNK_SECONDS, config.MAX_CHUNKS

    windows = pick_chunks(state.get("segments", []), total_seconds, chunk_seconds, max_chunks)
    if not windows:  # very short clip: just use the whole thing
        windows = [(0.0, total_seconds)]
    log.info("Scoring %d chunks of ~%d s: %s", len(windows), chunk_seconds, windows)

    work_dir = state.get("work_dir") or os.path.dirname(os.path.abspath(state["audio_path"]))
    chunks_path = os.path.join(work_dir, "chunks.txt")
    attempt = "retry" if state.get("small_chunks") else "initial"
    chunk_lines = [f"Accent chunking ({attempt} pass)", f"Chunks selected: {len(windows)}", ""]
    segments = state.get("segments", [])
    for index, (start, end) in enumerate(windows, start=1):
        chunk_text = " ".join(
            segment["text"].replace("\r", " ").replace("\n", " ").strip()
            for segment in segments
            if segment["end"] > start and segment["start"] < end and segment["text"].strip()
        )
        if not chunk_text:
            chunk_text = "(No transcript text overlaps this audio window.)"
        chunk_lines.append(f"Chunk {index} [{start:.2f}-{end:.2f}s]")
        chunk_lines.append(f"Transcript: {chunk_text}")
        chunk_lines.append("")
    _write_chunk_log(chunks_path, "\n".join(chunk_lines), "a" if state.get("small_chunks") else "w")
    log.info("Chunk details saved to %s", chunks_path)

    classifier = load_classifier()
    chunk_scores = []
    for index, (start, end) in enumerate(windows, start=1):
        samples = audio[int(start * config.SAMPLE_RATE):int(end * config.SAMPLE_RATE)]
        scores = classify_chunk(classifier, samples)
        chunk_scores.append(scores)
        best = max(scores, key=scores.get)
        log.debug("Chunk %.0f-%.0f s: %s (%.2f)", start, end, best, scores[best])
        _write_chunk_log(
            chunks_path,
            f"Chunk {index} result: {best} ({scores[best]:.4f})\n\n",
        )

    if not chunk_scores:
        raise FriendlyError("There was not enough audio to classify the accent.")

    average, top, agreement = average_scores(chunk_scores)
    log.info("Audio says '%s' with %.2f (agreement %.0f%% of %d chunks)",
             top, average[top], agreement * 100, len(chunk_scores))
    return {
        "accent_scores": {k: round(v, 4) for k, v in average.items()},
        "accent_top": top,
        "accent_confidence": round(average[top], 4),
        "chunk_agreement": round(agreement, 2),
        "chunks_used": len(chunk_scores),
    }
