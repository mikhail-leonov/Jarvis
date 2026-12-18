"""Offline wake-phrase spotting with a grammar-restricted Vosk recognizer."""
from __future__ import annotations

import json
import logging

from vosk import KaldiRecognizer, Model, SetLogLevel

from .audio import TARGET_RATE, Microphone, rms
from .events import bus

log = logging.getLogger("jarvis.wake")
SetLogLevel(-1)


class WakeWordDetector:
    def __init__(self, model_path, phrase: str = "listen jarvis"):
        self.phrase = phrase.lower().strip()
        words = self.phrase.split()
        # Restricting the vocabulary makes recognition fast and robust on a Pi.
        # Single words + [unk] stop the recognizer from forcing every sound into the phrase.
        grammar = [self.phrase, *words, "[unk]"]
        log.info("Loading wake-word model %s", model_path)
        self.model = Model(str(model_path))
        self.rec = KaldiRecognizer(self.model, TARGET_RATE, json.dumps(grammar))
        self.noise_floor = 200.0

    def _matches(self, text: str) -> bool:
        return self.phrase in " ".join(text.lower().split())

    def wait(self, mic: Microphone, stop_event=None, interrupt=None, threshold_fn=None) -> str | None:
        """Block until the wake phrase is heard.

        Returns "wake", "interrupt" (interrupt() returned True, e.g. a button on the
        debug page) or None if stop_event was set.
        """
        self.rec.Reset()
        last_heard = ""
        n = 0
        while not (stop_event and stop_event.is_set()):
            if interrupt and interrupt():
                self.rec.Reset()
                return "interrupt"
            frame = mic.read(timeout=0.3)
            if frame is None:
                continue
            # Track background noise level (slowly) for the command recorder.
            level = rms(frame)
            self.noise_floor = 0.97 * self.noise_floor + 0.03 * min(level, self.noise_floor * 3 + 50)
            n += 1
            if n % 2 == 0:
                bus.level(level, self.noise_floor, threshold_fn(self.noise_floor) if threshold_fn else 0)

            final = self.rec.AcceptWaveform(frame.tobytes())
            if final:
                text = json.loads(self.rec.Result()).get("text", "")
            else:
                text = json.loads(self.rec.PartialResult()).get("partial", "")

            # Show what the detector thinks it hears (helps tune mic/gain/phrase)
            if text and text != last_heard and text != "[unk]":
                bus.emit("wake_heard", text)
            last_heard = "" if final else text

            if text and self._matches(text):
                bus.emit("wake", f"wake phrase detected: \"{text}\"")
                self.rec.Reset()
                return "wake"
        return None
