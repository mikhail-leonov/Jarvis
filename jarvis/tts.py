"""Text-to-speech (Piper neural voice or eSpeak NG) with a pipelined speech queue."""
from __future__ import annotations

import io
import logging
import queue
import re
import shutil
import subprocess
import threading
import wave

from .audio import Speaker
from .config import resolve_path

log = logging.getLogger("jarvis.tts")


def clean_for_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)       # code blocks
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)      # markdown links
    text = re.sub(r"[*_#`>|~]+", " ", text)                   # markdown symbols
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)       # bullets
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]", "", text)  # emoji
    return re.sub(r"\s+", " ", text).strip()


class PiperTTS:
    def __init__(self, cfg):
        from piper import PiperVoice

        path = resolve_path(cfg.piper_voice)
        log.info("Loading Piper voice %s", path.name)
        self.voice = PiperVoice.load(str(path))
        self.length_scale = float(cfg.length_scale)

    def synthesize(self, text: str) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            if hasattr(self.voice, "synthesize_wav"):  # piper-tts >= 1.3
                from piper import SynthesisConfig

                self.voice.synthesize_wav(text, wf, syn_config=SynthesisConfig(length_scale=self.length_scale))
            else:  # piper-tts 1.2
                self.voice.synthesize(text, wf, length_scale=self.length_scale)
        return buf.getvalue()


class EspeakTTS:
    def __init__(self, cfg):
        self.exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not self.exe:
            raise RuntimeError("espeak-ng is not installed (sudo apt install espeak-ng)")
        self.voice = cfg.espeak_voice

    def synthesize(self, text: str) -> bytes:
        return subprocess.run([self.exe, "-v", self.voice, "--stdout", text], capture_output=True, check=True).stdout


def create_tts(cfg):
    if cfg.engine.lower() == "piper":
        try:
            return PiperTTS(cfg)
        except Exception as exc:  # missing voice/model -> still talk
            log.error("Piper unavailable (%s); falling back to eSpeak", exc)
    return EspeakTTS(cfg)


class SpeechQueue:
    """Synthesizes the next sentence while the current one is playing."""

    def __init__(self, tts, speaker: Speaker):
        self.tts = tts
        self.speaker = speaker
        self.texts: queue.Queue = queue.Queue()
        self.audio: queue.Queue = queue.Queue(maxsize=3)
        self._idle = threading.Event()
        self._idle.set()
        self._pending = 0
        self._lock = threading.Lock()
        threading.Thread(target=self._synth_loop, daemon=True, name="tts-synth").start()
        threading.Thread(target=self._play_loop, daemon=True, name="tts-play").start()

    def say(self, text: str):
        text = clean_for_speech(text)
        if not text:
            return
        with self._lock:
            self._pending += 1
            self._idle.clear()
        self.texts.put(text)

    def say_wav(self, data: bytes):
        """Queues audio that is already synthesized (e.g. a cached "Hmm...")."""
        with self._lock:
            self._pending += 1
            self._idle.clear()
        self.audio.put(data)

    def wait(self):
        self._idle.wait()

    def _done_one(self):
        with self._lock:
            self._pending -= 1
            if self._pending <= 0:
                self._pending = 0
                self._idle.set()

    def _synth_loop(self):
        while True:
            text = self.texts.get()
            try:
                self.audio.put(self.tts.synthesize(text))
            except Exception:
                log.exception("TTS failed for %r", text)
                self.audio.put(None)

    def _play_loop(self):
        while True:
            data = self.audio.get()
            try:
                if data:
                    self.speaker.play_wav_bytes(data)
            except Exception:
                log.exception("Playback failed")
            finally:
                self._done_one()
