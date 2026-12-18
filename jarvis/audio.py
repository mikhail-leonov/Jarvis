"""Microphone capture (16 kHz mono int16) and audio playback."""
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
import sounddevice as sd

log = logging.getLogger("jarvis.audio")

TARGET_RATE = 16000
BLOCK_SECONDS = 0.1  # 100 ms frames


def _parse_device(value):
    if value in ("", None):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


class _Resampler:
    """Streaming linear resampler (good enough for speech)."""

    def __init__(self, src_rate: int, dst_rate: int):
        self.ratio = src_rate / dst_rate
        self.pos = 0.0
        self.last = np.zeros(0, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.ratio == 1.0:
            return x
        buf = np.concatenate([self.last, x.astype(np.float32)])
        n_out = int((len(buf) - 1 - self.pos) / self.ratio) + 1
        if n_out <= 0:
            self.last = buf
            return np.zeros(0, dtype=np.float32)
        idx = self.pos + np.arange(n_out) * self.ratio
        out = np.interp(idx, np.arange(len(buf)), buf)
        consumed = int(idx[-1])
        self.pos = idx[-1] + self.ratio - consumed
        self.last = buf[consumed:]
        return out


class Microphone:
    """Continuously captures audio into a queue of 100 ms int16 frames at 16 kHz."""

    def __init__(self, device="", input_rate: int = 0, gain: float = 1.0):
        self.device = _parse_device(device)
        info = sd.query_devices(self.device, "input")
        self.rate = int(input_rate) if input_rate else int(info["default_samplerate"])
        self.gain = float(gain)
        self.frames: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=600)
        self._muted = threading.Event()
        self._resample = _Resampler(self.rate, TARGET_RATE)
        self._pending = np.zeros(0, dtype=np.float32)
        self._frame_len = int(TARGET_RATE * BLOCK_SECONDS)
        self.stream = sd.InputStream(
            device=self.device,
            samplerate=self.rate,
            channels=1,
            dtype="int16",
            blocksize=int(self.rate * BLOCK_SECONDS),
            callback=self._callback,
        )
        log.info("Microphone: %s @ %d Hz (resampled to %d Hz)", info["name"], self.rate, TARGET_RATE)

    def _callback(self, indata, _frames, _time, status):
        if status:
            log.debug("Mic status: %s", status)
        if self._muted.is_set():
            return
        samples = self._resample(indata[:, 0].astype(np.float32) * self.gain)
        self._pending = np.concatenate([self._pending, samples])
        while len(self._pending) >= self._frame_len:
            chunk = self._pending[: self._frame_len]
            self._pending = self._pending[self._frame_len :]
            frame = np.clip(chunk, -32768, 32767).astype(np.int16)
            try:
                self.frames.put_nowait(frame)
            except queue.Full:  # drop oldest audio rather than block the audio thread
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                self.frames.put_nowait(frame)

    def start(self):
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()

    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        try:
            return self.frames.get(timeout=timeout)
        except queue.Empty:
            return None

    def mute(self):
        """Ignore the mic (e.g. while Jarvis is speaking) so it can't hear itself."""
        self._muted.set()
        self.flush()

    def unmute(self):
        self.flush()
        self._muted.clear()

    def flush(self):
        self._pending = np.zeros(0, dtype=np.float32)
        while True:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                break


def rms(frame: np.ndarray) -> float:
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))


def pcm_to_wav_bytes(pcm: np.ndarray, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.astype(np.int16).tobytes())
    return buf.getvalue()


def list_playback_cards() -> list[tuple[str, str]]:
    """(card id, description) for each card in `aplay -l`."""
    try:
        out = subprocess.run(["aplay", "-l"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    cards, seen = [], set()
    for m in re.finditer(r"^card \d+: (\S+) \[([^\]]*)\]", out, re.M):
        if m.group(1) not in seen:
            seen.add(m.group(1))
            cards.append((m.group(1), m.group(2)))
    return cards


def pick_output_device() -> str:
    """With output_device empty, prefer a USB speaker, then the 3.5 mm jack, over HDMI.
    (The Pi's default is HDMI, which fails with "Unknown error 524" when no monitor is on.)"""
    cards = list_playback_cards()
    for want in ("usb", "headphones"):
        for card, desc in cards:
            if want in f"{card} {desc}".lower() and "hdmi" not in card.lower():
                return f"plughw:CARD={card},DEV=0"
    return ""


class Speaker:
    """Plays WAV data through `aplay` (works with ALSA, PulseAudio and PipeWire)."""

    _warned = False

    def __init__(self, device: str = ""):
        self.device = device or ""
        self._aplay = shutil.which("aplay")
        if not self._aplay:
            log.warning("aplay not found; install alsa-utils. Falling back to sounddevice.")
        elif not self.device:
            self.device = pick_output_device()
        log.info("Speaker: %s", self.device or "system default")
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def play_wav_bytes(self, data: bytes):
        if self._aplay:
            cmd = [self._aplay, "-q"]
            if self.device:
                cmd += ["-D", self.device]
            with self._lock:
                self._proc = subprocess.Popen(cmd + ["-"], stdin=subprocess.PIPE)
            try:
                self._proc.communicate(data)
                code = self._proc.returncode
            finally:
                with self._lock:
                    self._proc = None
            if code not in (0, None, -15) and not Speaker._warned:
                Speaker._warned = True
                cards = ", ".join(c for c, _ in list_playback_cards()) or "none found"
                log.warning("aplay failed on %s (playback cards: %s). Set [audio] output_device "
                            "in config.toml, e.g. \"plughw:CARD=<card>,DEV=0\". Error 524 means "
                            "HDMI with no monitor on.", self.device or "the default device", cards)
        else:
            with wave.open(io.BytesIO(data)) as wf:
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
                sd.play(pcm, wf.getframerate(), blocking=True)

    def play_pcm(self, pcm: np.ndarray, rate: int):
        self.play_wav_bytes(pcm_to_wav_bytes(pcm, rate))

    def stop(self):
        with self._lock:
            if self._proc and self._proc.poll() is None:
                self._proc.terminate()

    def beep(self, freq: float = 880.0, seconds: float = 0.12, rising: bool = True):
        rate = 22050
        t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
        f = np.linspace(freq, freq * (1.5 if rising else 0.67), t.size)
        tone = np.sin(2 * np.pi * np.cumsum(f) / rate)
        fade = np.minimum(1, np.minimum(t, seconds - t) / 0.01)
        self.play_pcm((tone * fade * 9000).astype(np.int16), rate)
