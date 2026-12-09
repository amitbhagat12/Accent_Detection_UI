"""
evaluation/ui.py - The "Evaluation" tab of the Streamlit app.

WHAT THIS FILE DOES
    - Lists finished evaluation runs (evaluation/results/<timestamp>/) and shows
      their metrics: headline numbers, per-accent table, confusion matrix,
      calibration, ablation, critic, speed, and every clip's prediction.
    - Can start a new evaluation run in the background (python evaluation/run_eval.py)
      and shows live progress while it works.

READ NEXT: evaluation/run_eval.py (the script this tab launches)
"""

import csv
import html
import importlib
import json
import os
import subprocess
import sys

import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
LABELS = os.path.join(HERE, "labels.csv")
config = importlib.import_module("01_config")


def pct(x):
    return f"{x:.1%}" if isinstance(x, (int, float)) else "n/a"


def name(label):
    return config.ACCENT_NAMES.get(label, label)


def list_runs():
    """Result folders that contain a metrics.json, newest first."""
    if not os.path.isdir(RESULTS):
        return []
    return sorted((d for d in os.listdir(RESULTS) if os.path.exists(os.path.join(RESULTS, d, "metrics.json"))),
                  reverse=True)


def count_labels():
    with open(LABELS, encoding="utf-8") as fh:
        lines = [l for l in fh if l.strip() and not l.lstrip().startswith("#")]
    return max(0, len(lines) - 1)  # minus the header


def kpi(label, value, sub=""):
    return (f"<div class='panel' style='text-align:center'><div class='sub'>{html.escape(label)}</div>"
            f"<div class='big' style='font-size:2rem'>{html.escape(str(value))}</div>"
            f"<div class='sub'>{html.escape(sub) or '&nbsp;'}</div></div>")


def confusion_html(labels, matrix):
    """Heat-map table: darker cell = more clips. The diagonal (correct) is green, errors are red."""
    top = max((c for row in matrix.values() for c in row.values()), default=1) or 1
    head = "".join(f"<th style='padding:.3rem .5rem;color:#475569;font-size:.78rem'>{html.escape(name(p))}</th>"
                   for p in labels)
    rows = ""
    for t in labels:
        cells = ""
        for p in labels:
            n = matrix[t][p]
            alpha = 0.12 + 0.88 * n / top if n else 0
            color = "5,150,105" if t == p else "220,38,38"
            bg = f"rgba({color},{alpha:.2f})" if n else "#f8fafc"
            fg = "#fff" if alpha > 0.55 else "#1e293b"
            cells += (f"<td style='text-align:center;padding:.45rem .6rem;background:{bg};color:{fg};"
                      f"border:1px solid #fff;font-weight:600'>{n or ''}</td>")
        rows += (f"<tr><th style='text-align:right;padding:.3rem .6rem;color:#475569;font-size:.8rem'>"
                 f"{html.escape(name(t))}</th>{cells}</tr>")
    return (f"<div class='panel' style='overflow-x:auto'><h4>🧩 Confusion matrix "
            f"<span class='sub'>(rows = true accent, columns = predicted)</span></h4>"
            f"<table style='border-collapse:collapse;width:100%'><tr><th></th>{head}</tr>{rows}</table></div>")


def show_results(folder):
    """Draw every metric of one finished run."""
    base = os.path.join(RESULTS, folder)
    with open(os.path.join(base, "metrics.json"), encoding="utf-8") as fh:
        m = json.load(fh)
    if "audio" in m and "per_class" not in m:
        st.warning("This run was saved by an older version. Recompute it with: "
                   f"python evaluation/run_eval.py --report-only evaluation/results/{folder}")
        return
    if "audio" not in m:
        st.warning("This run has no scored clips (every clip failed). See the failed list in summary.md.")
    else:
        a = m["audio"]
        cols = st.columns(5, gap="small")
        tiles = [("Top-1 accuracy", pct(a["top1"]), f"{m['clips_ok']} clips scored"),
                 ("Top-3 accuracy", pct(a["top3"]), "true accent in best 3"),
                 ("Macro-F1", f"{a['macro_f1']:.2f}", "fair across accents"),
                 ("Calibration error", f"{m['calibration']['ece']:.3f}", "0 = perfect"),
                 ("Mean time / clip", f"{m['latency']['mean_s']:.0f}s", f"{pct(m['failure_rate'])} failed")]
        for col, (l, v, s) in zip(cols, tiles):
            col.markdown(collapse_html(kpi(l, v, s)), unsafe_allow_html=True)

        st.markdown("<div class='section'>Per accent</div>", unsafe_allow_html=True)
        left, right = st.columns([1, 1.25], gap="medium")
        with left:
            rows = [{"Accent": name(l), "Clips": v["support"], "Precision": pct(v["precision"]),
                     "Recall": pct(v["recall"]), "F1": round(v["f1"], 2)} for l, v in m["per_class"].items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        with right:
            st.markdown(collapse_html(confusion_html(m["labels"], m["confusion"])), unsafe_allow_html=True)

        st.markdown("<div class='section'>Is the confidence trustworthy?</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.caption("Calibration: when the app says X% confident, how often is it right?")
            cal = pd.DataFrame([{"Confidence": f"{b['lo']:.1f}-{b['hi']:.1f}", "Clips": b["n"],
                                 "Mean confidence": pct(b["confidence"]), "Actual accuracy": pct(b["accuracy"])}
                                for b in m["calibration"]["bins"]])
            st.dataframe(cal, hide_index=True, width="stretch")
        with c2:
            st.caption("Accuracy vs coverage: answer only when confidence is above a threshold.")
            cov = pd.DataFrame([{"Threshold": c["threshold"], "Clips answered": pct(c["coverage"]),
                                 "Accuracy": pct(c["accuracy"])} for c in m["coverage"]])
            st.dataframe(cov, hide_index=True, width="stretch")

        st.markdown("<div class='section'>Do the other agents help?</div>", unsafe_allow_html=True)
        ab, cr = m["ablation"], m["critic"]
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            if ab["clips_with_text"]:
                rows = [("Audio only (current answer)", pct(ab["audio_only"])), ("Words only", pct(ab["words_only"])),
                        (f"Audio + words agree ({ab['agree_n']} clips)", pct(ab["agree_acc"])),
                        (f"They disagree ({ab['disagree_n']} clips): audio accuracy", pct(ab["disagree_audio_acc"]))]
                rows += [(f"Experimental fusion, word weight {w}", pct(v)) for w, v in ab["fusion"].items()]
                st.dataframe(pd.DataFrame(rows, columns=["Linguistic agent ablation", "Accuracy"]),
                             hide_index=True, width="stretch")
            else:
                st.info("The Linguistic agent found no accent-specific words in these transcripts "
                        "(common for formal speeches), so it can't be compared.")
        with c2:
            rows = [(f"Critic verdict: {v}", d["n"], pct(d["acc"])) for v, d in cr["by_verdict"].items()]
            rows.append(("Clips retried by the Critic", cr["retried_n"], pct(cr["retried_acc"])))
            st.dataframe(pd.DataFrame(rows, columns=["Critic", "Clips", "Accuracy"]),
                         hide_index=True, width="stretch")
            lg = m["linguistic"]
            if lg["grounded_rate"] is not None:
                st.caption(f"Clue grounding: {lg['clues_grounded']}/{lg['clues_total']} quoted clues "
                           f"really appear in the transcript ({pct(lg['grounded_rate'])}).")
            w = m["whisper_wer"]
            st.caption("Whisper word error rate: " + (f"{pct(w['mean_wer'])} over {w['n']} clips"
                                                      if w["n"] else "no reference transcripts supplied."))

        st.markdown("<div class='section'>Speed per agent</div>", unsafe_allow_html=True)
        steps = pd.DataFrame({"seconds": m["latency"]["per_step_mean_s"]})
        st.bar_chart(steps, horizontal=True, color="#6366f1")

    pred_path = os.path.join(base, "predictions.csv")
    if os.path.exists(pred_path):
        st.markdown("<div class='section'>Every clip</div>", unsafe_allow_html=True)
        df = pd.read_csv(pred_path)
        only_wrong = st.toggle("Show only mistakes and failures", value=False)
        if only_wrong:
            df = df[(df["correct"] == 0) | df["error"].notna()]
        st.dataframe(df, hide_index=True, width="stretch")
    summary = os.path.join(base, "summary.md")
    if os.path.exists(summary):
        with open(summary, "rb") as fh:
            st.download_button("📄 Download evaluation report (.md)", fh.read(),
                               file_name=f"evaluation_{folder}.md", mime="text/markdown")


def collapse_html(markup):
    return "".join(line.strip() for line in markup.splitlines())


@st.fragment(run_every=3)
def run_panel():
    """Start / watch a background evaluation run. Refreshes itself every 3 seconds."""
    proc = st.session_state.get("eval_proc")
    folder = st.session_state.get("eval_folder")
    total = st.session_state.get("eval_total", 0)
    running = proc is not None and proc.poll() is None
    if running or proc is not None:
        runs = os.path.join(RESULTS, folder, "runs.jsonl") if folder else ""
        done = sum(1 for _ in open(runs, encoding="utf-8")) if runs and os.path.exists(runs) else 0
        st.progress(min(done / total, 1.0) if total else 0.0,
                    text=f"{'Running' if running else 'Finished'}: {done} of {total} clips")
        if running:
            if st.button("⏹ Stop evaluation"):
                proc.terminate()
                st.rerun()
        else:
            code = proc.returncode
            st.session_state.pop("eval_proc")
            st.session_state["eval_last"] = folder
            if code not in (0, None) and done == 0:
                st.error("The evaluation stopped with an error. Check the terminal / logs folder.")
            st.rerun()
        return
    c1, c2 = st.columns([1, 2.4], gap="medium", vertical_alignment="bottom")
    limit = c1.number_input("Clips to run (0 = all)", min_value=0, max_value=500, value=3, step=1)
    n = count_labels()
    c2.caption(f"{n} labelled clips in evaluation/labels.csv. Each clip takes ~1-2 minutes "
               f"(download + Whisper + models), so start with a few.")
    if st.button("▶ Run evaluation", type="primary"):
        from datetime import datetime
        folder = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = os.path.join(RESULTS, folder)
        os.makedirs(out, exist_ok=True)
        cmd = [sys.executable, os.path.join(HERE, "run_eval.py"), "--resume", out]
        if limit:
            cmd += ["--limit", str(int(limit))]
        log = open(os.path.join(out, "run.log"), "w")
        st.session_state["eval_proc"] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                         cwd=os.path.dirname(HERE))
        st.session_state["eval_folder"] = folder
        st.session_state["eval_total"] = min(int(limit), n) if limit else n
        st.rerun()


def render():
    """Everything in the Evaluation tab."""
    st.markdown("<div class='section' style='margin-top:.4rem'>Evaluate the detector</div>", unsafe_allow_html=True)
    st.markdown("Run the pipeline on clips whose accent is **known** (`evaluation/labels.csv`) and measure "
                "how often it is right.")
    run_panel()
    runs = list_runs()
    if not runs:
        st.info("No finished evaluation yet. Click **Run evaluation** above, or run "
                "`python evaluation/run_eval.py` in a terminal.")
        return
    default = runs.index(st.session_state["eval_last"]) if st.session_state.get("eval_last") in runs else 0
    chosen = st.selectbox("Evaluation run", runs, index=default,
                          help="Folder names are the date and time the run started.")
    show_results(chosen)
