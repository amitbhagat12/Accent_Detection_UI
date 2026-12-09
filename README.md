# Multi-Agent Accent Detection System (beginner edition)

Give it a public video URL (YouTube, Loom or a direct `.mp4` link) or a video
file. It pulls out the audio, transcribes the English speech, works out the
speaker's English accent, and shows a short report:

- **Detected accent** and **confidence**
- **Evidence** (what the audio model heard, word clues from the transcript)
- **Top alternatives**
- A **plain-English explanation**

Everything runs locally on a normal laptop (CPU only). No paid APIs.

> **Recommended: videos of 5 minutes or less.** Longer videos work, but only the
> first 5 minutes are analysed (you will see a warning).

---

## How it works

Six agents share one Python dictionary (the "state"). LangGraph runs them in order:

```
 1 Video Processing  ->  2 Speech-to-Text  ->  3 Linguistic Analysis  ->  4 Accent Classification
   (yt-dlp, ffmpeg)       (faster-whisper)       (Qwen via Ollama)          (SpeechBrain ECAPA)
                                ^                                                   |
                                |                                                   v
                                +----- retry (at most once) ----- 5 Critic / Validation
                                                                                    |
                                                                                    v
                                                                           6 Reporting
```

| #   | Agent                 | What it does                                                                                      |
| --- | --------------------- | ------------------------------------------------------------------------------------------------- |
| 1   | Video Processing      | Downloads the video (or opens your file) and makes a 16 kHz mono WAV, max 5 minutes               |
| 2   | Speech-to-Text        | Transcribes with faster-whisper "small"                                                           |
| 3   | Linguistic Analysis   | Asks Qwen 2.5 7B for accent clues in the words (vocabulary, spelling, phrasing)                   |
| 4   | Accent Classification | Scores ~10 s chunks of speech with SpeechBrain and averages them                                  |
| 5   | Critic / Validation   | Checks: is it English? enough speech? confident enough? do audio and text agree? Retries or flags |
| 6   | Reporting             | Builds the final report and asks Qwen for a friendly explanation                                  |

The audio model (agent 4) is the main evidence. Word clues (agent 3) are
supporting evidence only, because most people's word choice says little
about their accent.

---

## Setup

You need **Python 3.10 to 3.13**, **ffmpeg** and **Ollama**.

### 1. Install ffmpeg

| System                | Command                                            |
| --------------------- | -------------------------------------------------- |
| Mac                   | `brew install ffmpeg`                              |
| Windows               | `winget install ffmpeg` (then open a new terminal) |
| Linux (Ubuntu/Debian) | `sudo apt install ffmpeg`                          |

Check it works: `ffmpeg -version`

### 2. Install Ollama and pull the Qwen model

1. Download Ollama from <https://ollama.com/download> and start it
   (on Mac/Windows it runs as an app; on Linux run `ollama serve`).
2. Download the model if it is not already installed:

   ```bash
   ollama pull qwen2.5:7b
   ```

   To try a different model, pull it and put `OLLAMA_MODEL=<name>` before
   the command (see 01_config.py).

The system still works without Ollama: it skips the word clues and writes a
simpler explanation, and tells you so in the report.

### 3. Install the Python packages

```bash
cd accent-detection-beginner
python -m venv .venv
# Mac/Linux:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install -r requirements.txt
```

The local Whisper and SpeechBrain model files in `faster-whisper/` and
`model-accent/` are loaded from disk, so those models do not need a Hugging Face
connection at runtime.

---

## Run it

**Web app (recommended):**

```bash
streamlit run 12_app.py
```

Open <http://localhost:8501>, paste a URL or upload a file, click **Detect accent**.
You'll see each agent's status (waiting, running, done, failed), how long it
took, and an expandable box with its output. At the end there's the report and
a **Download log file** button. Successful runs are also appended to
`important_results.txt` with the source, title, and top three accent scores.

**Terminal:**

```bash
python 11_cli.py "https://www.youtube.com/watch?v=VIDEO_ID"
python 11_cli.py my_talk.mp4
python 11_cli.py my_talk.mp4 --verbose   # also show log lines in the terminal
```

Example output:

```
[1/6] Downloading video and extracting audio... done (12.0s)
[2/6] Transcribing audio... done (45.3s)
[3/6] Analysing words and phrasing... done (20.1s)
[4/6] Classifying accent from audio... done (9.8s)
[5/6] Checking the results... done (0.0s)
[6/6] Writing the report... done (15.2s)

============================================================
  ACCENT REPORT: My talk
============================================================
  Detected accent : Australian
  Confidence      : 68% (High)
  ...
Log file: logs/run_20261207_101502.log
```

**Tests** (no internet, no models needed; they use fake data):

```bash
pytest -v
```

---

## Logs

Every run writes `logs/run_YYYYMMDD_HHMMSS.log` with timestamps and levels:
the start and end of each agent, its duration, its key outputs, and full
tracebacks if something fails. The terminal stays clean; the details are in
the file. The path is printed at the end of every run.

---

## How to read this code

The files are numbered in reading order. Each one starts with a header
saying what it does, where it fits, and which file to read next.

| File                     | Read it to learn                                                                                                  |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| `01_config.py`           | Every setting in one place. Also explains **how the numbered files are imported** (see below).                    |
| `02_logger.py`           | How one log file per run is created, and why the terminal only shows progress.                                    |
| `03_state.py`            | The shared state dict all agents read and write, and `FriendlyError` for user-facing messages.                    |
| `04_video_agent.py`      | Agent 1: download with yt-dlp/urllib, extract and trim audio with ffmpeg, `load_wav()`.                           |
| `05_transcribe_agent.py` | Agent 2: faster-whisper, given a numpy array (not a file path).                                                   |
| `06_linguistic_agent.py` | Agent 3: prompting Qwen through Ollama's HTTP API and cleaning its JSON answer.                                   |
| `07_accent_agent.py`     | Agent 4: choosing speech chunks, scoring them with SpeechBrain, averaging.                                        |
| `08_critic_agent.py`     | Agent 5: simple if/else rules that retry or flag weak results.                                                    |
| `09_report_agent.py`     | Agent 6: evidence, alternatives, explanation, and the terminal report layout.                                     |
| `10_graph.py`            | **The heart of the system**: LangGraph nodes, edges, the retry loop, and the wrapper that times/logs every agent. |
| `11_cli.py`              | The terminal interface and progress lines.                                                                        |
| `12_app.py`              | The Streamlit web app with live progress.                                                                         |
| `tests/`                 | `conftest.py` (fake data), `test_agents.py` (each agent alone), `test_pipeline.py` (the whole graph).             |

A good first pass: read 03 (the state), then 10 (the graph), then each agent's
`run()` function. Then go back for the helper functions.

### Why `importlib`?

`import 01_config` is a syntax error in Python: module names can't start with
a digit. So the files load each other like this:

```python
import importlib
config = importlib.import_module("01_config")
```

`import_module` takes the name as a string, so the digit is fine. It works
because the project folder is on Python's search path when you run
`python 11_cli.py` or `streamlit run 12_app.py`, and `pytest.ini` adds it for
the tests (`pythonpath = .`).

---

## Common problems

| Message                                           | Fix                                                                                                                                                                  |
| ------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| _ffmpeg is not installed_                         | Install ffmpeg (step 1) and open a new terminal.                                                                                                                     |
| _Ollama is not running_                           | Start the Ollama app, or run `ollama serve`.                                                                                                                         |
| _The Ollama model 'qwen2.5:7b' is not downloaded_ | `ollama pull qwen2.5:7b`                                                                                                                                             |
| _... is not a valid URL or an existing file_      | Check the link starts with `https://`, or the file path is right.                                                                                                    |
| _Could not download the video_                    | The video must be public. Try `pip install -U yt-dlp` (YouTube changes often).                                                                                       |
| _No speech was found_                             | Use a video where someone talks clearly.                                                                                                                             |
| Very slow                                         | Normal on first run (model downloads). Qwen on CPU can take a while per answer.                                                                                      |
| Intel Mac: `torch==2.8.0` not found               | PyTorch stopped making Intel Mac builds after 2.2. Use Python 3.11 and install `torch==2.2.2 torchaudio==2.2.2 speechbrain==1.0.3 "numpy<2"` instead of those lines. |

## Limitations

- The accent model knows 16 accents (from the CommonAccent dataset). A speaker
  with an accent outside that list gets the closest match, usually with low confidence.
- Short clips, music, or several speakers make results less reliable. The critic warns about these.
- Accent is not nationality. The report describes how someone sounds, nothing more.
