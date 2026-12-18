"""Speech-to-text: faster-whisper (default) or Vosk."""
from __future__ import annotations

import json
import logging

import numpy as np

from .audio import TARGET_RATE
from .config import resolve_path

log = logging.getLogger("jarvis.stt")


class WhisperSTT:
    def __init__(self, cfg):
        from faster_whisper import WhisperModel

        log.info("Loading Whisper model %s (%s)", cfg.whisper_model, cfg.whisper_compute_type)
        self.model = WhisperModel(
            cfg.whisper_model,
            device="cpu",
            compute_type=cfg.whisper_compute_type,
            cpu_threads=int(cfg.whisper_threads),
            download_root=str(resolve_path("models/whisper")),
        )
        self.language = cfg.language or None

    def transcribe(self, audio: np.ndarray) -> str:
        samples = audio.astype(np.float32) / 32768.0
        segments, _ = self.model.transcribe(
            samples,
            language=self.language,
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        # Drop segments Whisper itself thinks are not speech (noise it turned into words)
        return " ".join(s.text.strip() for s in segments
                        if not (s.no_speech_prob > 0.6 and s.avg_logprob < -0.8)).strip()


class VoskSTT:
    def __init__(self, cfg):
        from vosk import KaldiRecognizer, Model

        log.info("Loading Vosk model %s", cfg.vosk_model)
        self.model = Model(str(resolve_path(cfg.vosk_model)))
        self._Kaldi = KaldiRecognizer

    def transcribe(self, audio: np.ndarray) -> str:
        rec = self._Kaldi(self.model, TARGET_RATE)
        rec.AcceptWaveform(audio.astype(np.int16).tobytes())
        return json.loads(rec.FinalResult()).get("text", "").strip()


def create_stt(cfg):
    if cfg.engine.lower() == "vosk":
        return VoskSTT(cfg)
    return WhisperSTT(cfg)
