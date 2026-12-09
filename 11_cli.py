"""
11_cli.py - Run the system from the terminal.

WHAT THIS FILE DOES
    Usage:
        python 11_cli.py "https://www.youtube.com/watch?v=..."
        python 11_cli.py my_video.mp4
        python 11_cli.py my_video.mp4 --verbose     (also show log lines in the terminal)

    Prints one clean progress line per agent, for example:
        [1/6] Downloading video and extracting audio... done (12.0s)
        [2/6] Transcribing audio... done (45.3s)
    then the final report, then the path of the log file.

WHERE IT FITS IN THE FLOW
    You -> 11_cli.py -> 10_graph.run_pipeline() -> agents 04..09 -> report printed here.

READ NEXT: 12_app.py
"""

import argparse   # reads the command-line arguments
import importlib
import logging
import sys

config = importlib.import_module("01_config")
logger_setup = importlib.import_module("02_logger")


def print_progress(step, info):
    """
    Called by the graph every time a step starts or finishes.

    Inputs:  step name (e.g. "video") and info {"status", "duration", "attempt", "output"}.
    Output:  none (prints to the terminal).
    Why:     gives the user live, minimal feedback while slow models run.
    """
    names = [name for name, _ in config.STEPS]
    number = names.index(step) + 1
    label = dict(config.STEPS)[step]
    retry = " (retry)" if info.get("attempt", 1) > 1 else ""
    if info["status"] == "running":
        # end="" keeps the cursor on the same line; flush=True shows it right away.
        print(f"[{number}/6] {label}{retry}...", end="", flush=True)
    elif info["status"] == "done":
        print(f" done ({info['duration']}s)")
    elif info["status"] == "failed":
        print(f" FAILED ({info['duration']}s)")


def main(argv=None):
    """
    Inputs:  command-line arguments (argv=None means "read them from sys.argv").
    Output:  exit code: 0 = success, 1 = failure.
    Why:     the entry point when you run `python 11_cli.py ...`.
    """
    parser = argparse.ArgumentParser(description="Detect the English accent of a speaker in a video.")
    parser.add_argument("source", help="Video URL (YouTube, Loom, direct MP4) or a local file path")
    parser.add_argument("--verbose", action="store_true", help="also print log messages in the terminal")
    args = parser.parse_args(argv)

    # CRITICAL hides normal log lines in the terminal; they still go to the file.
    log_path = logger_setup.setup_logging(logging.INFO if args.verbose else logging.CRITICAL)
    print(f"Analysing: {args.source}")
    print("(Recommended: videos of 5 minutes or less. Loading the models can make the first run slower.)\n")

    try:
        graph = importlib.import_module("10_graph")  # imported here so a missing package is reported nicely
        state = graph.run_pipeline(args.source, on_progress=print_progress)
    except KeyboardInterrupt:
        print("\nStopped by user.")
        print(f"\nLog file: {log_path}")
        return 1
    except Exception as exc:
        logging.getLogger("11_cli").exception("Run crashed")
        print(f"\nSomething went wrong: {exc}")
        print(f"\nLog file: {log_path}")
        return 1

    if state.get("error"):
        print(f"\nError: {state['error']}")
        exit_code = 1
    else:
        report_agent = importlib.import_module("09_report_agent")
        print()
        print(report_agent.format_report(state["report"]))
        exit_code = 0

    print(f"\nLog file: {log_path}")
    return exit_code


if __name__ == "__main__":  # true only when this file is run directly, not imported
    sys.exit(main())
