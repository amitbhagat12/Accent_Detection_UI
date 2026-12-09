# Evaluating the accent detector

This folder measures how often the system is **right**, not just whether the code runs.

## 1. Get labelled clips
Put one clip per line in `evaluation/labels.csv`:

```
source,true_accent,ref_transcript
https://www.youtube.com/watch?v=XXXX,American,
/Users/you/clips/speaker1.mp4,Australian,
```

- **source**: URL or local audio/video file.
- **true_accent**: `American`, `Canadian`, `British`, `Scottish`, `Welsh`, `Irish`, `Australian`, `New Zealand`, `Indian`, ... (or model labels like `us`, `england`).
- **ref_transcript** (optional): correct text, only for the Whisper word-error-rate check.

Aim for **5+ clips per accent** and only speakers whose accent you are sure of.
Use clips the accent model could not have trained on.

**Common Voice test split** (if downloaded):
```
python evaluation/make_commonvoice_labels.py /path/to/cv-corpus/en --per-accent 20
python evaluation/run_eval.py --labels evaluation/labels_cv.csv
```
Those clips are ~5 s, so the Critic will flag them; ignore its section for that dataset.

## 2. Run
Ollama must be running for the word-analysis agent.
```
python evaluation/run_eval.py --limit 3          # quick smoke test first
python evaluation/run_eval.py                    # full run
python evaluation/run_eval.py --resume evaluation/results/<folder>        # continue after an interruption
python evaluation/run_eval.py --report-only evaluation/results/<folder>   # recompute metrics, no models
```

## 3. Read the results (`evaluation/results/<timestamp>/`)
| File | What it is |
|---|---|
| `summary.md` | The report: all tables below |
| `predictions.csv` | One row per clip; filter `correct = 0` to study mistakes |
| `confusion.csv` | True accent (rows) vs predicted (columns) |
| `metrics.json` | Same numbers for scripts/plots |
| `runs.jsonl` | Raw per-clip results (lets you resume / recompute) |

### What the report measures
1. **Answer quality:** top-1 / top-3 accuracy, macro-F1 (so "American" can't hide weak accents), per-accent precision/recall, confusion matrix.
2. **Calibration (ECE):** is "78% confident" right ~78% of the time? Plus **accuracy vs coverage**: if the app only answered above a confidence threshold, how much more accurate would it be?
3. **Ablation:** audio-only vs words-only vs "both agree" vs a simple experimental fusion. This shows whether the Linguistic agent adds value.
4. **Critic:** accuracy of `ok` vs `flagged` results, and of clips that were retried.
5. **Components:** share of LLM "clues" that really appear in the transcript (hallucination check) and Whisper WER.
6. **Speed and failures:** mean/p95 time per clip and per agent, failure rate.

## Caveats
- The model knows 16 Common Voice accents; speakers outside them (or with mixed accents) will be wrong by design.
- Accent labels are fuzzy (US vs Canada, England vs Scotland), so read the confusion matrix, not just accuracy.
- Small test sets are noisy: with 5 clips per accent, one mistake moves recall by 20 points.

Unit tests for the metric code: `pytest tests/test_evaluation.py`.
