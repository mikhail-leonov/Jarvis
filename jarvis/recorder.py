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
    """Records from right after the wake word until you stop talking.

    Nothing you say is thrown away here: short or quiet sounds are kept and the
    speech-to-text step decides whether they were words (noise is dropped there).
    Returns None only if nothing at all rose above the speech threshold."""
    threshold = speech_threshold(noise_floor, cfg)
    start_frames = int(cfg.start_timeout / BLOCK_SECONDS)
    silence_frames = int(cfg.end_silence / BLOCK_SECONDS)
    max_frames = int(cfg.max_seconds / BLOCK_SECONDS)
    preroll = 5  # keep 500 ms before the first loud frame so the first syllable isn't cut
    # Skip only the very end of the word "jarvis" (the detector fires slightly early).
    settle_frames = max(0, int(float(getattr(cfg, "settle_seconds", 0.15)) / BLOCK_SECONDS))
    min_voiced = 3  # ~300 ms of loud frames before silence may end the recording
    # End of phrase: a frame also counts as quiet when it falls well below your own
    # speaking level (the room or the webcam's automatic gain can stay above the threshold).
    end_ratio = float(getattr(cfg, "end_ratio", 0.35))
    speech_level = 0.0

    log.debug("Recording (threshold %.0f, noise %.0f)", threshold, noise_floor)
    buffer: list[np.ndarray] = []
    first_loud = None  # index in buffer of the first loud frame
    quiet = 0
    voiced = 0
    elapsed = 0
    end_threshold = threshold

    while True:
        frame = mic.read(timeout=1.0)
        if frame is None:
            continue
        level = rms(frame)
        bus.level(level, noise_floor, threshold)
        elapsed += 1
        if elapsed <= settle_frames:
            continue
        buffer.append(frame)

        if first_loud is None:
            if level > threshold:
                first_loud = len(buffer) - 1
                voiced, speech_level = 1, level
            elif elapsed >= start_frames:
                bus.emit("no_speech", f"no speech within {cfg.start_timeout:.0f}s "
                         f"(level never above {threshold:.0f})")
                return None
            continue

        end_threshold = max(threshold, speech_level * end_ratio)
        if level > end_threshold:
            quiet = 0
            voiced += 1
            # follow the loud parts of your voice: rise fast, fall slowly
            speech_level = level if level > speech_level else 0.95 * speech_level + 0.05 * level
        else:
            quiet += 1

        if quiet >= silence_frames:
            if voiced >= min_voiced:
                log.debug("End of phrase: %.1fs quiet (level %.0f < %.0f, speech level %.0f)",
                          quiet * BLOCK_SECONDS, level, end_threshold, speech_level)
                break
            if elapsed >= start_frames:
                log.debug("Only %d loud frame(s) by the timeout; letting speech-to-text decide", voiced)
                break
            # a short sound so far: keep it and keep listening (you may be about to talk)
        if len(buffer) - (first_loud or 0) >= max_frames:
            bus.emit("info", f"stopped at the {cfg.max_seconds:.0f}s limit: the level never dropped below "
                     f"{end_threshold:.0f} (speech {speech_level:.0f}, noise {noise_floor:.0f}). "
                     "Raise end_ratio in [recorder] if this keeps happening.")
            break

    start = max(0, first_loud - preroll)
    end = len(buffer) - max(0, quiet - 3)  # drop most of the trailing silence
    return np.concatenate(buffer[start:end])
