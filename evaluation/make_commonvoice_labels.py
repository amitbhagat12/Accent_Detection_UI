"""
evaluation/make_commonvoice_labels.py - Build labels.csv from a Common Voice download.

WHAT THIS FILE DOES
    Reads <cv_folder>/test.tsv (columns `path` and `accents`), keeps clips whose
    accent the model knows, picks N clips per accent, and writes a labels file.
    Use the TEST split: the accent model was trained on the train split, so
    testing on it would look better than it really is.

HOW TO RUN
    python evaluation/make_commonvoice_labels.py /path/to/cv-corpus/en --per-accent 20
    python evaluation/run_eval.py --labels evaluation/labels_cv.csv

NOTE: Common Voice clips are ~5 seconds, shorter than the Critic's minimum speech
(config.MIN_SPEECH_SECONDS), so the Critic will flag them. The accuracy of the
audio model is still valid; ignore the Critic section for this dataset.
"""

import argparse
import csv
import importlib
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation import metrics as M  # noqa: E402

config = importlib.import_module("01_config")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cv_folder", help="folder containing test.tsv and clips/")
    parser.add_argument("--per-accent", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels_cv.csv"))
    args = parser.parse_args()

    by_accent = defaultdict(list)
    with open(os.path.join(args.cv_folder, "test.tsv"), newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            label = M.normalize_label(row.get("accents") or row.get("accent"))
            if label:
                by_accent[label].append(os.path.join(args.cv_folder, "clips", row["path"]))

    rng = random.Random(args.seed)  # fixed seed = the same clips every time
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["source", "true_accent", "ref_transcript"])
        for label, paths in sorted(by_accent.items()):
            for path in rng.sample(paths, min(args.per_accent, len(paths))):
                writer.writerow([path, label, ""])
            print(f"{config.ACCENT_NAMES[label]:<22} {min(args.per_accent, len(paths))} of {len(paths)} clips")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
