"""
02_logger.py - Logging set-up: one log file per run, quiet terminal.

WHAT THIS FILE DOES
    Creates logs/run_YYYYMMDD_HHMMSS.log and connects Python's `logging`
    module to it. Everything (DEBUG and up) goes to the file. Only warnings
    and errors go to the terminal, so the terminal stays clean and shows
    the step-by-step progress lines printed by 11_cli.py.

WHERE IT FITS IN THE FLOW
    11_cli.py and 12_app.py call setup_logging() once at the start of a run.
    Every other file just does `log = logging.getLogger(__name__)` and logs.

READ NEXT: 03_state.py
"""

import importlib
import logging
import os
from datetime import datetime

config = importlib.import_module("01_config")  # see 01_config.py for why importlib

# Shared format: "2026-12-07 10:15:02 | INFO    | 04_video_agent | message"
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(console_level=logging.WARNING):
    """
    Start logging for a new run.

    Inputs:  console_level - the lowest level shown in the terminal
             (WARNING by default, so INFO/DEBUG details only go to the file).
    Output:  the path of the new log file, as a string.
    Why:     every run gets its own file, so you can open it afterwards
             and see exactly what happened, with timestamps.
    """
    os.makedirs(config.LOG_DIR, exist_ok=True)  # create logs/ if it is missing
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(config.LOG_DIR, f"run_{stamp}.log")

    root = logging.getLogger()  # the "root" logger receives every message
    root.setLevel(logging.DEBUG)

    # Remove handlers from an earlier run (Streamlit re-runs code in the same
    # process, and we don't want each message written twice).
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)  # the file gets everything
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    console_handler = logging.StreamHandler()  # prints to the terminal
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    # Some libraries are very chatty at DEBUG level; keep them at INFO.
    for noisy in ("urllib3", "httpx", "httpcore", "numba", "matplotlib", "filelock", "fsspec", "torio"):
        logging.getLogger(noisy).setLevel(logging.INFO)

    logging.getLogger(__name__).info("Logging to %s", log_path)
    return log_path
