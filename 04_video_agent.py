"""
04_video_agent.py - Agent 1 of 6: Video Processing Agent.

WHAT THIS FILE DOES
    Takes the user's input (a YouTube/Loom/MP4 URL or a local file),
    gets the media onto disk, and uses ffmpeg to turn it into a
    16 kHz mono WAV file of at most 5 minutes. That WAV file is what
    every later agent listens to.

    It also has load_wav(), a small helper that reads the WAV into a
    numpy array. 05_transcribe_agent.py and 07_accent_agent.py use it.

WHERE IT FITS IN THE FLOW
    [video] -> transcribe -> linguistic -> accent -> critic -> report
    Reads:  state["source"], state["work_dir"]
    Writes: title, audio_path, video_seconds, audio_seconds, warnings

READ NEXT: 05_transcribe_agent.py
"""

import importlib
import logging
import os
import shutil       # shutil.which() tells us if a program (ffmpeg) is installed
import subprocess   # runs ffmpeg / ffprobe as separate programs
import urllib.request # Downloads direct file URLs.
from urllib.parse import urlparse #Used to analyze URLs.

import numpy as np
import soundfile as sf  # reads and writes WAV files

config = importlib.import_module("01_config")
state_mod = importlib.import_module("03_state")
FriendlyError = state_mod.FriendlyError

log = logging.getLogger("04_video_agent")

# File endings we can download directly without yt-dlp.
DIRECT_EXTENSIONS = (".mp4", ".mov", ".m4v", ".webm", ".mkv", ".mp3", ".wav", ".m4a")


def check_ffmpeg():
    """
    Make sure ffmpeg is installed.

    Inputs:  none.  Output: none (raises FriendlyError if missing).
    Why:     without ffmpeg we cannot pull audio out of a video, and the raw
             Python error ("FileNotFoundError: ffmpeg") is confusing.
    """
    if shutil.which("ffmpeg") is None:
        raise FriendlyError(
            "ffmpeg is not installed (or not on your PATH). Install it with "
            "'brew install ffmpeg' (Mac), 'winget install ffmpeg' (Windows) or "
            "'sudo apt install ffmpeg' (Linux), then open a new terminal."
        )


def is_url(text):
    """
    Inputs:  any string.  Output: True if it looks like an http(s) URL.
    Why:     to decide between "download it" and "it's a local file".
    """
    parts = urlparse(text)
    return parts.scheme in ("http", "https") and "." in parts.netloc


def download_direct(url, folder):
    """
    Download a direct media link (e.g. https://site.com/talk.mp4).

    Inputs:  url, folder to save into.  Output: path of the saved file.
    Why:     a plain file link doesn't need yt-dlp; urllib is enough.
    """
    extension = os.path.splitext(urlparse(url).path)[1] or ".mp4"
    path = os.path.join(folder, "source" + extension)
    log.info("Direct download %s -> %s", url, path)
    request = urllib.request.Request(url, headers={"User-Agent": "accent-detector"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(path, "wb") as out:
            shutil.copyfileobj(response, out)  # copy the bytes in small pieces
    except Exception as exc:
        log.exception("Direct download failed")
        raise FriendlyError(f"Could not download {url}. Is the link correct and public? ({exc})")
    return path


def download_with_ytdlp(url, folder):
    """
    Download YouTube, Loom and many other sites with yt-dlp.

    Inputs:  url, folder.  Output: (path of the saved file, video title).
    Why:     these sites don't give a plain file link; yt-dlp knows how to
             find the real media stream. We ask for audio only (smaller).
    """
    import yt_dlp  # imported here so the tests don't need it

    options = {
        "format": "bestaudio/best",      # audio-only if possible, else the full video
        "outtmpl": os.path.join(folder, "source.%(ext)s"),  # file name pattern
        "noplaylist": True,              # if the URL is a playlist, only take one video
        "quiet": True,                   # don't print yt-dlp's own progress bars
        "no_warnings": True,
    }
    if os.name == "nt":
        # Use Windows' trusted roots, which may include certificates missing from certifi.
        options["compat_opts"] = ["no-certifi"]
    log.info("yt-dlp download %s", url)
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)  # download=True saves the file
            path = ydl.prepare_filename(info)            # the name it was saved under
    except Exception as exc:
        log.exception("yt-dlp failed")
        raise FriendlyError(
            f"Could not download the video from {url}. Check that the link is correct "
            "and the video is public. If YouTube changed something, update yt-dlp with "
            f"'pip install -U yt-dlp'. (Details: {str(exc)[:200]})"
        )
    log.info("yt-dlp saved '%s' to %s", info.get("title"), path)
    return path, info.get("title") or "video"


def get_duration(path):
    """
    Ask ffprobe (installed with ffmpeg) how long a media file is.

    Inputs:  path.  Output: length in seconds, or None if unknown.
    Why:     to warn the user when the video is longer than 5 minutes.
    """
    command = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=noprint_wrappers=1:nokey=1", path]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        return float(result.stdout.strip())
    except Exception:  # ffprobe missing, or no duration in the file
        log.warning("Could not read the duration of %s", path)
        return None


def extract_audio(media_path, wav_path):
    """
    Convert any video/audio file to a 16 kHz mono WAV, trimmed to 5 minutes.

    Inputs:  media_path (anything ffmpeg can read), wav_path (output file).
    Output:  none (the WAV file is written to wav_path).
    Why:     the speech models need one standard audio format.
    """
    command = [
        "ffmpeg", "-y",                # -y = overwrite the output if it exists
        "-loglevel", "error",          # only print real errors
        "-i", media_path,              # -i = input file
        "-vn",                         # -vn = drop the video stream
        "-ac", "1",                    # -ac 1 = one audio channel (mono)
        "-ar", str(config.SAMPLE_RATE),  # -ar = sample rate (16000 Hz)
        "-t", str(config.MAX_SECONDS),   # -t = stop after this many seconds
        wav_path,
    ]
    log.debug("Running: %s", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not os.path.exists(wav_path):
        log.error("ffmpeg failed: %s", result.stderr)
        raise FriendlyError(
            "ffmpeg could not read the audio from this file. Is it a real video "
            f"or audio file? (ffmpeg said: {result.stderr.strip()[:200]})"
        )


def load_wav(path):
    """
    Read a WAV file into a numpy array of float32 numbers between -1 and 1.

    Inputs:  path to a 16 kHz WAV.  Output: 1-D numpy array (mono samples).
    Why:     both models want raw numbers, not a file path. Passing a numpy
             array to faster-whisper also avoids a known bug where newer
             PyAV versions reject one of its file-decoding options.
    """
    samples, sample_rate = sf.read(path, dtype="float32")
    if samples.ndim > 1:            # stereo file? average the channels into mono
        samples = samples.mean(axis=1)
    if sample_rate != config.SAMPLE_RATE:
        raise ValueError(f"Expected {config.SAMPLE_RATE} Hz audio, got {sample_rate} Hz")
    return np.ascontiguousarray(samples, dtype=np.float32)  # one tidy block of memory


def run(state):
    """
    The agent itself.

    Inputs:  state with "source" (URL or file path) and "work_dir".
    Output:  dict with title, audio_path, video_seconds, audio_seconds, warnings.
    Why:     every later agent needs a clean, short WAV file to work on.
    """
    source = (state.get("source") or "").strip()
    folder = state.get("work_dir") or config.WORK_DIR
    os.makedirs(folder, exist_ok=True)
    warnings = list(state.get("warnings", []))  # copy, so we don't change the old list

    check_ffmpeg()

    # 1. Get the media file onto disk.
    if not source:
        raise FriendlyError("Please give a video URL or upload a file.")
    if os.path.exists(source):                       # a file on this computer
        media_path, title = source, os.path.basename(source)
    elif is_url(source):
        if urlparse(source).path.lower().endswith(DIRECT_EXTENSIONS):
            media_path, title = download_direct(source, folder), os.path.basename(urlparse(source).path)
        else:
            media_path, title = download_with_ytdlp(source, folder)
    else:
        raise FriendlyError(
            f"'{source}' is not a valid URL or an existing file. "
            "URLs must start with http:// or https://"
        )

    # 2. Check the length and warn if it is over 5 minutes.
    video_seconds = get_duration(media_path)
    if video_seconds and video_seconds > config.MAX_SECONDS:
        message = (f"The video is {video_seconds / 60:.1f} minutes long. Only the first "
                   f"{config.MAX_SECONDS // 60} minutes are analysed.")
        log.warning(message)
        warnings.append(message)

    # 3. Extract the audio.
    wav_path = os.path.join(folder, "audio_16k.wav")
    extract_audio(media_path, wav_path)
    audio_seconds = sf.info(wav_path).duration  # length of the WAV, in seconds
    log.info("Audio ready: %s (%.1f s)", wav_path, audio_seconds)

    return {
        "title": title,
        "audio_path": wav_path,
        "video_seconds": video_seconds or audio_seconds,
        "audio_seconds": audio_seconds,
        "warnings": warnings,
    }
