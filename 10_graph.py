"""
10_graph.py - Connects the 6 agents into a LangGraph workflow.

WHAT THIS FILE DOES
    LangGraph lets us describe the workflow as a graph:
      - each agent is a NODE (a function: state in, updates out)
      - EDGES say which node runs next
      - a CONDITIONAL EDGE picks the next node by looking at the state
        (used after the critic to retry a step, and after any failure to stop)

        video -> transcribe -> linguistic -> accent -> critic -> report -> END
                     ^                         ^          |
                     |_________________________|__________|  (retry, at most once each)

    Every agent is wrapped by make_node(), which handles the boring parts
    in ONE place: logging start/end, timing, catching errors, recording the
    step's status for the progress display, and calling on_progress().

WHERE IT FITS IN THE FLOW
    11_cli.py and 12_app.py call run_pipeline(source, on_progress).

READ NEXT: 11_cli.py
"""

import importlib
import logging
import os
import time
import traceback
from datetime import datetime

from langgraph.graph import END, StateGraph

config = importlib.import_module("01_config")
state_mod = importlib.import_module("03_state")
FriendlyError = state_mod.FriendlyError

# step name -> the agent module that does the work (each has a run(state) function)
AGENTS = {
    "video": importlib.import_module("04_video_agent"),
    "transcribe": importlib.import_module("05_transcribe_agent"),
    "linguistic": importlib.import_module("06_linguistic_agent"),
    "accent": importlib.import_module("07_accent_agent"),
    "critic": importlib.import_module("08_critic_agent"),
    "report": importlib.import_module("09_report_agent"),
}
STEP_NAMES = [name for name, _ in config.STEPS]       # ["video", "transcribe", ...]
STEP_LABELS = dict(config.STEPS)                      # {"video": "Downloading video ...", ...}

log = logging.getLogger("10_graph")


def shorten(value, limit=300):
    """
    Make a value small enough to show in a progress box or log line.

    Inputs:  any value.  Output: the same value with long text/lists cut down.
    Why:     a 5-minute transcript would flood the screen.
    """
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + f"... ({len(value)} characters)"
    if isinstance(value, list) and len(value) > 5:
        return [shorten(v, limit) for v in value[:5]] + [f"... {len(value) - 5} more"]
    if isinstance(value, list):
        return [shorten(v, limit) for v in value]
    if isinstance(value, dict):
        return {k: shorten(v, limit) for k, v in value.items()}
    return value


def make_node(step, on_progress):
    """
    Wrap one agent so it logs, times itself and never crashes the program.

    Inputs:  step - the step name, e.g. "video"
             on_progress - a function on_progress(step, info) or None.
             info = {"status", "duration", "output", "attempt"}
    Output:  a function node(state) -> updates, ready for LangGraph.
    Why:     writing this once here keeps every agent file short and simple.
    """
    agent = AGENTS[step]
    number = STEP_NAMES.index(step) + 1  # 1-based, for "[2/6]"

    def report_progress(state, info):
        """Store the step's info in state["steps"] and tell the UI/CLI."""
        steps = dict(state.get("steps", {}))
        steps[step] = info
        if on_progress:
            on_progress(step, info)
        return steps

    def node(state):
        attempt = state.get("steps", {}).get(step, {}).get("attempt", 0) + 1  # 2 = a retry
        steps = report_progress(state, {"status": "running", "duration": None, "output": None, "attempt": attempt})
        state = {**state, "steps": steps}  # {**a, "k": v} = copy of dict a with one key changed
        log.info("[%d/6] START %s (attempt %d)", number, step, attempt)
        started = time.time()
        try:
            updates = agent.run(state)
            status, error = "done", None
        except FriendlyError as exc:      # a problem we expected and can explain
            log.error("[%d/6] %s failed: %s", number, step, exc)
            log.debug("Traceback:\n%s", traceback.format_exc())  # full details, log file only
            updates, status, error = {}, "failed", str(exc)
        except Exception as exc:          # a bug or something unexpected
            log.exception("[%d/6] %s crashed", number, step)  # .exception() adds the full traceback
            updates, status = {}, "failed"
            error = f"Unexpected error in the {step} step: {exc}. See the log file for details."
        duration = round(time.time() - started, 1)

        output = shorten({k: v for k, v in updates.items() if k != "steps"})
        if error:
            output = {"error": error}
            updates["error"] = error
        log.info("[%d/6] END %s: %s in %.1fs", number, step, status, duration)
        log.debug("[%d/6] %s output: %s", number, step, output)
        updates["steps"] = report_progress(state, {"status": status, "duration": duration,
                                                   "output": output, "attempt": attempt})
        return updates

    return node


def next_or_stop(next_step):
    """
    Inputs:  the name of the normal next step.
    Output:  a routing function for a conditional edge.
    Why:     if a step failed (state["error"] is set) we jump to END
             instead of running the remaining agents on missing data.
    """
    def route(state):
        return END if state.get("error") else next_step
    return route


def after_critic(state):
    """
    Inputs:  state after the critic ran.  Output: name of the next node.
    Why:     this is where the critic's decision becomes a real retry.
    """
    if state.get("error"):
        return END
    return state.get("retry_step") or "report"  # "" (no retry) -> "report"


def build_graph(on_progress=None):
    """
    Inputs:  optional on_progress callback (see make_node).
    Output:  a compiled LangGraph app with an .invoke(state) method.
    Why:     builds the picture at the top of this file in code.
    """
    graph = StateGraph(state_mod.AccentState)
    for step in STEP_NAMES:
        graph.add_node(step, make_node(step, on_progress))

    graph.set_entry_point("video")
    # Normal path: each step goes to the next one, unless it failed.
    for current, following in zip(STEP_NAMES[:4], STEP_NAMES[1:5]):  # video..accent -> next
        graph.add_conditional_edges(current, next_or_stop(following))
    # The critic can send us back to "transcribe" or "accent", or on to "report".
    graph.add_conditional_edges("critic", after_critic)
    graph.add_edge("report", END)
    return graph.compile()


def run_pipeline(source, on_progress=None):
    """
    Run the whole system on one video.

    Inputs:  source - URL or file path; on_progress - optional callback.
    Output:  the final state dict (check state["error"] and state["report"]).
    Why:     the single entry point used by the CLI, the web app and the tests.
    """
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    work_dir = os.path.join(config.WORK_DIR, run_id)  # a fresh folder per run
    start_state = {
        "source": source,
        "work_dir": work_dir,
        "warnings": [],
        "retries": {},
        "steps": {name: {"status": "waiting", "duration": None, "output": None, "attempt": 0}
                  for name in STEP_NAMES},
    }
    log.info("Run %s started for %s", run_id, source)
    # recursion_limit caps the number of steps, a safety net against loops.
    final_state = build_graph(on_progress).invoke(start_state, {"recursion_limit": 20})
    log.info("Run %s finished (error=%s)", run_id, final_state.get("error"))
    return final_state
