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

import numpy as np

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


def ai_voice_effect(pcm: np.ndarray, rate: int, amount: float) -> np.ndarray:
    """A light "AI assistant" sheen: a short room-like reverb plus a faint doubled voice.
    amount 0 = off, 0.3 = subtle, 1 = strong. Cheap enough for a Pi (pure numpy)."""
    if amount <= 0 or pcm.size == 0:
        return pcm
    x = pcm.astype(np.float32)
    tail = int(0.25 * rate)
    y = np.concatenate([x, np.zeros(tail, np.float32)])
    wet = np.zeros_like(y)
    # a few early reflections (metallic, close room) ...
    for ms, g in ((11, 0.45), (17, 0.35), (23, 0.28), (31, 0.2), (43, 0.14), (61, 0.09)):
        d = int(rate * ms / 1000)
        wet[d:] += g * y[:-d]
    # ... and a faint copy 6 ms late, which gives the slightly synthetic double voice
    d = int(rate * 0.006)
    wet[d:] += 0.35 * y[:-d]
    out = y + amount * wet
    peak = np.max(np.abs(out)) or 1.0
    out *= min(1.0, 30000.0 / peak) if peak > 30000 else 1.0
    return out.astype(np.int16)


class PiperTTS:
    def __init__(self, cfg):
        from piper import PiperVoice

        path = resolve_path(cfg.piper_voice)
        log.info("Loading Piper voice %s", path.name)
        self.voice = PiperVoice.load(str(path))
        self.length_scale = float(cfg.length_scale)
        # pitch < 1 = deeper. Done by synthesizing faster and playing at a lower sample
        # rate, so the speed stays the same and it costs nothing on the Pi.
        self.pitch = float(cfg.get("pitch", 1.0)) or 1.0
        self.effect = float(cfg.get("effect", 0.0))
        self.speaker_id = None
        name = str(cfg.get("piper_speaker", "") or "")
        if name:
            ids = getattr(self.voice.config, "speaker_id_map", {}) or {}
            if name.isdigit():
                self.speaker_id = int(name)
            elif name in ids:
                self.speaker_id = ids[name]
            else:
                log.warning("Speaker %r not in this voice (has: %s); using the default",
                            name, ", ".join(ids) or "one speaker")
        log.info("Voice %s%s, pitch %.2f, effect %.2f", path.stem,
                 f" ({name})" if self.speaker_id is not None else "", self.pitch, self.effect)

    def synthesize(self, text: str) -> bytes:
        length = self.length_scale * self.pitch
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            if hasattr(self.voice, "synthesize_wav"):  # piper-tts >= 1.3
                from piper import SynthesisConfig

                self.voice.synthesize_wav(text, wf, syn_config=SynthesisConfig(
                    length_scale=length, speaker_id=self.speaker_id))
            else:  # piper-tts 1.2
                self.voice.synthesize(text, wf, length_scale=length, speaker_id=self.speaker_id)
        if self.pitch == 1.0 and self.effect <= 0:
            return buf.getvalue()
        buf.seek(0)
        with wave.open(buf, "rb") as wf:
            rate = wf.getframerate()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        pcm = ai_voice_effect(pcm, rate, self.effect)
        out = io.BytesIO()
        with wave.open(out, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(round(rate * self.pitch)))
            wf.writeframes(pcm.tobytes())
        return out.getvalue()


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
