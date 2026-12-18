"""Records one spoken command after the wake phrase, ending on silence."""
from __future__ import annotations

import logging

import numpy as np

from .audio import BLOCK_SECONDS, Microphone, rms
from .events import bus

log = logging.getLogger("jarvis.recorder")


def speech_threshold(noise_floor: float, cfg) -> float:
    return max(float(cfg.min_energy), noise_floor * float(cfg.energy_ratio))


def record_command(mic: Microphone, noise_floor: float, cfg) -> np.ndarray | None:
    threshold = speech_threshold(noise_floor, cfg)
    start_frames = int(cfg.start_timeout / BLOCK_SECONDS)
    silence_frames = int(cfg.end_silence / BLOCK_SECONDS)
    max_frames = int(cfg.max_seconds / BLOCK_SECONDS)
    preroll = 3  # keep 300 ms before speech starts so the first syllable isn't cut

    log.debug("Recording (threshold %.0f, noise %.0f)", threshold, noise_floor)
    buffer: list[np.ndarray] = []
    speaking = False
    waited = 0
    quiet = 0
    voiced = 0

    while True:
        frame = mic.read(timeout=1.0)
        if frame is None:
            continue
        level = rms(frame)
        bus.level(level, noise_floor, threshold)
        loud = level > threshold

        if not speaking:
            buffer.append(frame)
            buffer = buffer[-preroll:]
            waited += 1
            if loud:
                speaking = True
                voiced = 1
            elif waited >= start_frames:
                bus.emit("no_speech", f"no speech within {cfg.start_timeout:.0f}s (level never above {threshold:.0f})")
                return None
            continue

        buffer.append(frame)
        if loud:
            quiet = 0
            voiced += 1
        else:
            quiet += 1
        if quiet >= silence_frames or len(buffer) >= max_frames:
            break

    if voiced < 3:  # under ~300 ms of speech: probably a click or cough
        bus.emit("no_speech", "ignored a very short sound (click/cough?)")
        return None
    audio = np.concatenate(buffer)
    return audio
