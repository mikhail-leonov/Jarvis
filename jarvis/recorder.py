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
    # The wake detector fires mid-word, so the tail of "jarvis" (and the pause while you
    # wait for the beep) reaches the recorder first. Ignore the first moment after the
    # wake phrase, and treat a short blip as noise: keep waiting for real speech.
    settle_frames = max(0, int(float(getattr(cfg, "settle_seconds", 0.4)) / BLOCK_SECONDS))
    min_voiced = 3  # under ~300 ms of speech counts as a click or cough
    # End of phrase: a fixed threshold misses it when the room (or the webcam's automatic
    # gain) stays a little above the wake-time noise floor. So once you're talking, a frame
    # also counts as quiet when it falls well below your own speaking level.
    end_ratio = float(getattr(cfg, "end_ratio", 0.35))
    speech_level = 0.0

    log.debug("Recording (threshold %.0f, noise %.0f)", threshold, noise_floor)
    buffer: list[np.ndarray] = []
    speaking = False
    quiet = 0
    voiced = 0
    elapsed = 0
    blips = 0

    while True:
        frame = mic.read(timeout=1.0)
        if frame is None:
            continue
        level = rms(frame)
        bus.level(level, noise_floor, threshold)
        elapsed += 1
        if elapsed <= settle_frames:
            continue
        loud = level > threshold

        if not speaking:
            buffer.append(frame)
            buffer = buffer[-preroll:]
            if loud:
                speaking = True
                voiced = 1
                speech_level = level
            elif elapsed >= start_frames:
                if blips:
                    bus.emit("no_speech", f"only short sounds within {cfg.start_timeout:.0f}s (click/cough?)")
                    return None
                bus.emit("no_speech", f"no speech within {cfg.start_timeout:.0f}s (level never above {threshold:.0f})")
                return None
            continue

        buffer.append(frame)
        end_threshold = max(threshold, speech_level * end_ratio)
        if level > end_threshold:
            quiet = 0
            voiced += 1
            # follow the loud parts of your voice: rise fast, fall slowly
            speech_level = level if level > speech_level else 0.95 * speech_level + 0.05 * level
        else:
            quiet += 1
        if quiet >= silence_frames and voiced < min_voiced:
            # Too short to be a command: drop it and keep listening until start_timeout.
            blips += 1
            log.debug("Ignored a short sound (%d loud frames), still waiting for speech", voiced)
            if elapsed >= start_frames:
                bus.emit("no_speech", f"only short sounds within {cfg.start_timeout:.0f}s (click/cough?)")
                return None
            speaking, quiet, voiced = False, 0, 0
            buffer = buffer[-preroll:]
            continue
        if quiet >= silence_frames:
            log.debug("End of phrase: %.1fs quiet (level %.0f < %.0f, speech level %.0f)",
                      quiet * BLOCK_SECONDS, level, end_threshold, speech_level)
            break
        if len(buffer) >= max_frames:
            bus.emit("info", f"stopped at the {cfg.max_seconds:.0f}s limit: the level never dropped below "
                     f"{end_threshold:.0f} (speech {speech_level:.0f}, noise {noise_floor:.0f}). "
                     "Raise end_ratio in [recorder] if this keeps happening.")
            break

    if blips:
        log.debug("Skipped %d short sound(s) before the command", blips)
    audio = np.concatenate(buffer)
    return audio
