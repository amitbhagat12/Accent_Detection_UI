import os

from faster_whisper import WhisperModel

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
model = WhisperModel(
    os.path.join(PROJECT_DIR, "faster-whisper"),
    device="cpu",
    compute_type="int8"
)

print("Model loaded successfully")