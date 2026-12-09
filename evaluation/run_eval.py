"""
evaluation/run_eval.py - Measure how good the accent detector really is.

WHAT THIS FILE DOES
    1. Reads evaluation/labels.csv  (columns: source, true_accent [, ref_transcript])
    2. Runs every clip through the real pipeline (10_graph.run_pipeline).
       Each finished clip is saved right away to runs.jsonl, so an interrupted
       run can continue with --resume.
    3. Computes the metrics and writes them to evaluation/results/<timestamp>/:
         summary.md        - the readable report (tables)
         metrics.json      - the same numbers for other tools
         predictions.csv   - one row per clip (find the mistakes quickly)
         confusion.csv     - true accent (rows) vs predicted accent (columns)

HOW TO RUN (from the project folder, with the venv active)
    python evaluation/run_eval.py                      # full run
    python evaluation/run_eval.py --limit 5            # quick smoke test
    python evaluation/run_eval.py --resume results/<timestamp>   # continue a run
    python evaluation/run_eval.py --report-only results/<timestamp>   # recompute metrics only

READ NEXT: evaluation/README.md
"""

import argparse
import csv
import importlib
import json
import os
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # project folder, so the numbered modules import

config = importlib.import_module("01_config")
logger_setup = importlib.import_module("02_logger")
from evaluation import metrics as M  # noqa: E402

FUSION_WEIGHTS = (0.1, 0.2, 0.3, 0.5)


def read_labels(path):
    """Read labels.csv -> list of {source, true, ref_transcript}. Lines starting with # are skipped."""
    rows, skipped = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        lines = [line for line in fh if line.strip() and not line.lstrip().startswith("#")]
    for row in csv.DictReader(lines):
        source = (row.get("source") or "").strip()
        true = M.normalize_label(row.get("true_accent"))
        if not source:
            continue
        if true is None:
            skipped.append((source, row.get("true_accent")))
            continue
        rows.append({"source": source, "true": true, "ref_transcript": (row.get("ref_transcript") or "").strip()})
    for source, label in skipped:
        print(f"WARNING: skipped {source}: unknown accent label {label!r}")
    return rows


def run_one(row):
    """Run the pipeline on one clip and keep only what the metrics need."""
    from importlib import import_module
    graph = import_module("10_graph")
    started = time.time()
    try:
        state = graph.run_pipeline(row["source"])
    except Exception as exc:  # the graph catches agent errors; this is a last resort
        state = {"error": f"crashed: {exc}", "steps": {}}
    total = round(time.time() - started, 1)
    ling = state.get("linguistic", {}) or {}
    steps = state.get("steps", {})
    return {
        **row,
        "error": state.get("error"),
        "title": state.get("title", ""),
        "scores": state.get("accent_scores", {}),
        "pred": state.get("accent_top"),
        "confidence": state.get("accent_confidence"),
        "chunk_agreement": state.get("chunk_agreement"),
        "chunks_used": state.get("chunks_used"),
        "ling_available": bool(ling.get("available")),
        "ling_pred": M.normalize_label(ling.get("likely_accent")),
        "ling_conf": ling.get("confidence", 0.0),
        "ling_clues": ling.get("clues", []),
        "verdict": state.get("verdict"),
        "retried": [n for n, i in steps.items() if i.get("attempt", 0) > 1],
        "language": state.get("language"),
        "speech_seconds": state.get("speech_seconds"),
        "transcript": state.get("transcript", ""),
        "step_seconds": {n: i.get("duration") for n, i in steps.items() if i.get("duration") is not None},
        "total_seconds": total,
    }


def pct(x):
    return f"{x:.1%}"


def table(headers, rows):
    """Markdown table."""
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def evaluate(records):
    """All metrics from the saved records. Returns (metrics dict, markdown text, confusion matrix, labels)."""
    ok = [r for r in records if not r.get("error") and r.get("pred")]
    failed = [r for r in records if r.get("error") or not r.get("pred")]
    labels = sorted({r["true"] for r in ok} | {r["pred"] for r in ok})
    true = [r["true"] for r in ok]
    pred = [r["pred"] for r in ok]
    conf = [r["confidence"] or 0.0 for r in ok]
    correct = [int(t == p) for t, p in zip(true, pred)]

    result = {"clips_total": len(records), "clips_ok": len(ok), "clips_failed": len(failed),
              "failure_rate": len(failed) / len(records) if records else 0.0}
    if not ok:
        return result, "# Evaluation\n\nNo clip finished successfully.\n", {}, []

    per_class, macro_f1 = M.per_class(true, pred, labels)
    matrix = M.confusion_matrix(true, pred, labels)
    result["labels"] = labels
    result["per_class"] = per_class
    result["confusion"] = matrix
    result["audio"] = {"top1": M.accuracy(true, pred),
                       "top3": M.topk_accuracy(true, [r["scores"] for r in ok], 3),
                       "macro_f1": macro_f1}
    cal_rows, ece = M.calibration(conf, correct)
    result["calibration"] = {"ece": ece, "bins": cal_rows}
    result["coverage"] = M.coverage_accuracy(conf, correct)

    # --- ablation: audio vs words vs agreement vs fusion
    with_text = [r for r in ok if r["ling_available"] and r["ling_pred"]]
    words_acc = M.accuracy([r["true"] for r in with_text], [r["ling_pred"] for r in with_text])
    audio_same = M.accuracy([r["true"] for r in with_text], [r["pred"] for r in with_text])
    agree = [r for r in with_text if r["ling_pred"] == r["pred"]]
    disagree = [r for r in with_text if r["ling_pred"] != r["pred"]]
    fusion = {}
    for w in FUSION_WEIGHTS:
        fused = [M.fuse(r["scores"], r["ling_pred"], r["ling_conf"], w) for r in with_text]
        fusion[w] = M.accuracy([r["true"] for r in with_text], fused)
    result["ablation"] = {
        "clips_with_text": len(with_text), "audio_only": audio_same, "words_only": words_acc,
        "agree_n": len(agree), "agree_acc": M.accuracy([r["true"] for r in agree], [r["pred"] for r in agree]),
        "disagree_n": len(disagree),
        "disagree_audio_acc": M.accuracy([r["true"] for r in disagree], [r["pred"] for r in disagree]),
        "fusion": {str(w): a for w, a in fusion.items()},
    }

    # --- critic
    by_verdict = {}
    for verdict in ("ok", "flagged"):
        group = [r for r in ok if r.get("verdict") == verdict]
        by_verdict[verdict] = {"n": len(group), "acc": M.accuracy([r["true"] for r in group], [r["pred"] for r in group])}
    retried = [r for r in ok if r["retried"]]
    result["critic"] = {"by_verdict": by_verdict, "retried_n": len(retried),
                        "retried_acc": M.accuracy([r["true"] for r in retried], [r["pred"] for r in retried])}

    # --- linguistic grounding + transcription
    g = t = 0
    for r in ok:
        gg, tt = M.clue_grounding(r["ling_clues"], r["transcript"])
        g, t = g + gg, t + tt
    wers = [M.wer(r["ref_transcript"], r["transcript"]) for r in ok if r["ref_transcript"]]
    result["linguistic"] = {"clues_total": t, "clues_grounded": g, "grounded_rate": g / t if t else None}
    result["whisper_wer"] = {"n": len(wers), "mean_wer": M.mean(wers) if wers else None}

    # --- speed
    totals = [r["total_seconds"] for r in ok]
    step_names = [n for n, _ in config.STEPS]
    result["latency"] = {"mean_s": M.mean(totals), "p95_s": M.percentile(totals, 95),
                         "per_step_mean_s": {n: M.mean(r["step_seconds"].get(n, 0) for r in ok) for n in step_names}}

    # --- markdown
    name = lambda label: config.ACCENT_NAMES.get(label, label)  # noqa: E731
    md = ["# Accent detector - evaluation report", "",
          f"Generated {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')} - "
          f"models: `{config.ACCENT_MODEL_ID}`, Whisper `{os.path.basename(config.WHISPER_MODEL)}`, "
          f"Ollama `{config.OLLAMA_MODEL}`", "",
          f"**Clips:** {len(records)} total, {len(ok)} scored, {len(failed)} failed "
          f"({pct(result['failure_rate'])} failure rate)", "",
          "## 1. Final answer quality (audio model = the reported accent)", "",
          table(["Metric", "Value"], [["Top-1 accuracy", pct(result["audio"]["top1"])],
                                      ["Top-3 accuracy", pct(result["audio"]["top3"])],
                                      ["Macro-F1", f"{macro_f1:.3f}"]]), "",
          "### Per accent", "",
          table(["Accent", "Clips", "Precision", "Recall", "F1"],
                [[name(l), v["support"], pct(v["precision"]), pct(v["recall"]), f"{v['f1']:.2f}"]
                 for l, v in per_class.items()]), "",
          "### Calibration (is 78% confidence right 78% of the time?)", "",
          f"Expected Calibration Error: **{ece:.3f}** (0 = perfect; over ~0.15 means over/under-confident)", "",
          table(["Confidence bin", "Clips", "Mean confidence", "Actual accuracy"],
                [[f"{b['lo']:.1f}-{b['hi']:.1f}", b["n"], pct(b["confidence"]), pct(b["accuracy"])] for b in cal_rows]), "",
          "### Accuracy vs coverage (answer only when confidence >= threshold)", "",
          table(["Threshold", "Clips answered", "Accuracy"],
                [[f"{c['threshold']:.1f}", pct(c["coverage"]), pct(c["accuracy"])] for c in result["coverage"]]), "",
          "## 2. Ablation: do the word clues help?", ""]
    a = result["ablation"]
    if with_text:
        md += [f"On the {a['clips_with_text']} clips where the Linguistic agent ran:", "",
               table(["Variant", "Accuracy"],
                     [["Audio only (current answer)", pct(a["audio_only"])],
                      ["Words only", pct(a["words_only"])],
                      [f"Audio+words agree ({a['agree_n']} clips)", pct(a["agree_acc"])],
                      [f"Audio+words disagree ({a['disagree_n']} clips) - audio accuracy", pct(a["disagree_audio_acc"])]]
                     + [[f"Experimental fusion (word weight {w})", pct(acc)] for w, acc in fusion.items()]), ""]
    else:
        ran = sum(r["ling_available"] for r in ok)
        md += [(f"The Linguistic agent ran on {ran} clip(s) but answered 'unknown' every time: the transcripts had no "
                "accent-specific words (typical for formal speeches). This is a finding, not an error."
                if ran else "The Linguistic agent never produced a result (is Ollama running?)."), ""]
    md += ["## 3. Does the Critic help?", "",
           table(["Critic verdict", "Clips", "Accuracy"],
                 [[v, d["n"], pct(d["acc"])] for v, d in by_verdict.items()]),
           "", f"Clips where a retry happened: {len(retried)} (accuracy {pct(result['critic']['retried_acc'])})", "",
           "## 4. Component checks", "",
           f"- **Clue grounding:** {g}/{t} quoted clues really appear in the transcript"
           + (f" ({pct(g / t)})" if t else "") + " - the rest are hallucinated.",
           f"- **Whisper WER:** " + (f"{pct(result['whisper_wer']['mean_wer'])} over {len(wers)} clips with a reference transcript"
                                      if wers else "no `ref_transcript` column filled in, skipped."), "",
           "## 5. Speed", "",
           f"Mean {result['latency']['mean_s']:.1f}s per clip, 95th percentile {result['latency']['p95_s']:.1f}s.", "",
           table(["Agent", "Mean seconds"], [[n, f"{s:.1f}"] for n, s in result["latency"]["per_step_mean_s"].items()]), ""]
    if failed:
        md += ["## 6. Failed clips", ""] + [f"- `{r['source']}`: {r.get('error')}" for r in failed] + [""]
    return result, "\n".join(md), matrix, labels


def write_outputs(out_dir, records):
    """Write summary.md, metrics.json, predictions.csv and confusion.csv."""
    result, markdown, matrix, labels = evaluate(records)
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(markdown)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    with open(os.path.join(out_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["source", "true", "pred", "correct", "confidence", "words_pred", "verdict", "retried", "seconds", "error"])
        for r in records:
            writer.writerow([r["source"], r["true"], r.get("pred"), int(r["true"] == r.get("pred")),
                             r.get("confidence"), r.get("ling_pred"), r.get("verdict"),
                             ";".join(r.get("retried", [])), r.get("total_seconds"), r.get("error") or ""])
    if matrix:
        with open(os.path.join(out_dir, "confusion.csv"), "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["true \\ predicted"] + labels)
            for t in labels:
                writer.writerow([t] + [matrix[t][p] for p in labels])
    return markdown


def load_runs(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Evaluate the accent detector on labelled clips.")
    parser.add_argument("--labels", default=os.path.join(HERE, "labels.csv"))
    parser.add_argument("--limit", type=int, help="only the first N clips (smoke test)")
    parser.add_argument("--resume", metavar="DIR", help="continue an interrupted run in this results folder")
    parser.add_argument("--report-only", metavar="DIR", help="recompute metrics from DIR/runs.jsonl without running models")
    args = parser.parse_args()

    if args.report_only:
        out_dir = os.path.abspath(args.report_only)
        print(write_outputs(out_dir, load_runs(os.path.join(out_dir, "runs.jsonl"))))
        return

    rows = read_labels(args.labels)
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        sys.exit(f"No usable rows in {args.labels}. Add lines like:  https://youtu.be/xxxx,American")

    out_dir = os.path.abspath(args.resume) if args.resume else os.path.join(
        HERE, "results", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    runs_path = os.path.join(out_dir, "runs.jsonl")
    records = load_runs(runs_path)
    done = {r["source"] for r in records}
    logger_setup.setup_logging()

    for i, row in enumerate(rows, 1):
        if row["source"] in done:
            print(f"[{i}/{len(rows)}] skip (already done) {row['source']}")
            continue
        print(f"[{i}/{len(rows)}] {row['source']}  (true: {row['true']})", flush=True)
        record = run_one(row)
        records.append(record)
        with open(runs_path, "a", encoding="utf-8") as fh:  # saved immediately: safe to interrupt
            fh.write(json.dumps(record, default=str) + "\n")
        print(f"      -> {record.get('pred') or 'FAILED: ' + str(record.get('error'))}"
              f"  ({record['total_seconds']}s)", flush=True)

    print(write_outputs(out_dir, [r for r in records if r["source"] in {x['source'] for x in rows}]))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
