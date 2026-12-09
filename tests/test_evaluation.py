"""tests/test_evaluation.py - Tests for the evaluation metrics and the runner (no real models)."""

import importlib
import json

import pytest

from evaluation import metrics as M

run_eval = importlib.import_module("evaluation.run_eval")


def test_normalize_label_handles_friendly_names():
    assert M.normalize_label("American") == "us"
    assert M.normalize_label("British (England)") == "england"
    assert M.normalize_label("us") == "us"
    assert M.normalize_label("Indian and South Asian (India, Pakistan)") == "indian"
    assert M.normalize_label("Klingon") is None


def test_accuracy_topk_and_macro_f1():
    true = ["us", "us", "england", "canada"]
    pred = ["us", "canada", "england", "canada"]
    assert M.accuracy(true, pred) == 0.75
    scores = [{"us": .6, "canada": .3}, {"canada": .5, "us": .4}, {"england": .9}, {"canada": 1}]
    assert M.topk_accuracy(true, scores, 1) == 0.75
    assert M.topk_accuracy(true, scores, 2) == 1.0
    rows, macro = M.per_class(true, pred, ["us", "england", "canada"])
    assert rows["us"]["recall"] == 0.5 and rows["us"]["precision"] == 1.0
    assert 0 < macro < 1


def test_confusion_matrix_counts():
    m = M.confusion_matrix(["us", "us", "canada"], ["us", "canada", "canada"], ["us", "canada"])
    assert m["us"] == {"us": 1, "canada": 1} and m["canada"] == {"us": 0, "canada": 1}


def test_calibration_perfect_and_overconfident():
    _, ece = M.calibration([0.8] * 10, [1] * 8 + [0] * 2)
    assert ece == pytest.approx(0.0)
    _, ece = M.calibration([0.9] * 10, [1] * 5 + [0] * 5)
    assert ece == pytest.approx(0.4)


def test_coverage_accuracy_drops_low_confidence():
    rows = M.coverage_accuracy([0.9, 0.2], [1, 0], thresholds=(0.0, 0.5))
    assert rows[0] == {"threshold": 0.0, "coverage": 1.0, "accuracy": 0.5}
    assert rows[1] == {"threshold": 0.5, "coverage": 0.5, "accuracy": 1.0}


def test_wer_and_clue_grounding():
    assert M.wer("the cat sat", "the cat sat") == 0
    assert M.wer("the cat sat", "the dog sat") == pytest.approx(1 / 3)
    assert M.clue_grounding([{"text": "g'day"}, {"text": "bloody oath"}], "Well G'day mate") == (1, 2)


def test_fuse_can_flip_a_close_call():
    assert M.fuse({"us": .5, "canada": .45}, "canada", 0.8, 0.2) == "canada"
    assert M.fuse({"us": .5, "canada": .45}, "canada", 0.8, 0.0) == "us"


def test_read_labels_skips_comments_and_unknown_accents(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("# comment\nsource,true_accent,ref_transcript\na.mp4,American,\nb.mp4,Martian,\n")
    rows = run_eval.read_labels(str(path))
    assert rows == [{"source": "a.mp4", "true": "us", "ref_transcript": ""}]


def test_end_to_end_with_fake_models(fake_models, fake_wav, tmp_path):
    rows = [{"source": fake_wav, "true": "australia", "ref_transcript": ""}]
    record = run_eval.run_one(rows[0])
    assert record["pred"] == "australia" and record["ling_pred"] == "australia"
    out = tmp_path / "out"
    out.mkdir()
    markdown = run_eval.write_outputs(str(out), [record])
    assert "Top-1 accuracy" in markdown and "100.0%" in markdown
    assert json.loads((out / "metrics.json").read_text())["audio"]["top1"] == 1.0
    assert (out / "predictions.csv").exists() and (out / "confusion.csv").exists()
