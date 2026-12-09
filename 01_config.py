"""
01_config.py - All the settings in one place.

WHAT THIS FILE DOES
    Holds every number, name and folder the project uses, so you can change
    the behaviour of the whole system without hunting through the code.

WHERE IT FITS IN THE FLOW
    Every other file imports this one. Its only action is a small PATH fix for ffmpeg.

HOW THE NUMBERED FILES ARE IMPORTED
    Python's normal `import 01_config` is a syntax error, because a module
    name may not start with a digit. So the other files use:

        import importlib
        config = importlib.import_module("01_config")

    importlib.import_module() takes the name as a plain string, so the digit
    is fine. It works because this folder is on Python's search path whenever
    you run `python 11_cli.py`, `streamlit run 12_app.py` or `pytest`.

READ NEXT: 02_logger.py
"""

import os  # used to read optional settings from environment variables

# Absolute root of this project. Using __file__ keeps model paths correct even
# when the app or CLI is launched from another working directory.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Some launchers start Python with a short PATH, so ffmpeg may not be found
# even though it is installed. Adding these folders at the END keeps anything
# already on PATH first.
for folder in (
    "/opt/homebrew/bin",  # Apple Silicon
    "/usr/local/bin",     # Intel Mac
):
    if os.path.isdir(folder) and folder not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = os.environ.get("PATH", os.defpath) + os.pathsep + folder

# ---------------------------------------------------------------------------
# Folders (created automatically when needed)
# ---------------------------------------------------------------------------
LOG_DIR = os.path.join(PROJECT_DIR, "logs")
WORK_DIR = os.path.join(PROJECT_DIR, "work")
MODELS_DIR = os.path.join(PROJECT_DIR, "pretrained_models")
RESULTS_FILE = os.path.join(PROJECT_DIR, "important_results.txt")

# ---------------------------------------------------------------------------
# Audio settings
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000        # 16 kHz: both Whisper and SpeechBrain expect this
MAX_SECONDS = 5 * 60       # we only process the first 5 minutes of a video

# ---------------------------------------------------------------------------
# Speech-to-text (faster-whisper)
# ---------------------------------------------------------------------------
WHISPER_COMPUTE_TYPE = "int8"  # int8 = smaller numbers, faster on a normal CPU
# The downloaded CTranslate2 model is stored in the project folder.
WHISPER_MODEL = os.path.join(PROJECT_DIR, "faster-whisper")
# ---------------------------------------------------------------------------
# Accent classification (SpeechBrain)
# ---------------------------------------------------------------------------
ACCENT_MODEL_ID = "Jzuluaga/accent-id-commonaccent_ecapa"  # name on Hugging Face
ACCENT_MODEL_DIR = os.path.join(PROJECT_DIR, "model-accent")
CHUNK_SECONDS = 10         # we score the audio in 10-second pieces...
MAX_CHUNKS = 12            # ...and use at most 12 of them (2 minutes of speech)
RETRY_CHUNK_SECONDS = 6    # on a retry we use smaller pieces for a second look
RETRY_MAX_CHUNKS = 20

# The model gives a similarity score (-1 to 1) per accent. They are multiplied by
# this number before being turned into percentages. 30 is the usual training value
# for this kind of model; a smaller number gives more cautious percentages.
ACCENT_SCORE_SCALE = 30

# The model answers with short labels. These are the friendly names we show.
ACCENT_NAMES = {
    "us": "American",
    "canada": "Canadian",
    "england": "British (England)",
    "scotland": "Scottish",
    "wales": "Welsh",
    "ireland": "Irish",
    "australia": "Australian",
    "newzealand": "New Zealand",
    "indian": "Indian / South Asian",
    "african": "African",
    "philippines": "Filipino",
    "malaysia": "Malaysian",
    "singapore": "Singaporean",
    "hongkong": "Hong Kong",
    "bermuda": "Bermudian",
    "southatlandtic": "South Atlantic",  # (this spelling comes from the model itself)
}

# ---------------------------------------------------------------------------
# Local LLM (Ollama + Qwen). os.getenv lets you override without editing code,
# for example:  OLLAMA_MODEL=qwen2.5:7b python 11_cli.py <url>
# ---------------------------------------------------------------------------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_TIMEOUT = 600       # seconds to wait for an answer (a local model on CPU is slow)

# ---------------------------------------------------------------------------
# Critic (validation) thresholds
# ---------------------------------------------------------------------------
MIN_SPEECH_SECONDS = 10    # less speech than this = result is unreliable
LOW_CONFIDENCE = 0.35      # top accent score below 35% = "low confidence"
MIN_ENGLISH_PROB = 0.5     # Whisper's "this is English" probability
MAX_RETRIES_PER_STEP = 1   # the critic may re-run a step at most once

# The 6 agents, in order. Used for progress lines like "[2/6] ...".
STEPS = [
    ("video", "Downloading video and extracting audio"),
    ("transcribe", "Transcribing audio"),
    ("linguistic", "Analysing words and phrasing"),
    ("accent", "Classifying accent from audio"),
    ("critic", "Checking the results"),
    ("report", "Writing the report"),
]
