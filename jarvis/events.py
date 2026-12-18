"""Debug event bus: every step of the pipeline reports here.

Events go to (1) the console/journal in readable colour, (2) logs/conversations.jsonl,
and (3) any live subscribers such as the web debug page.
"""
from __future__ import annotations

import json
import logging
import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

log = logging.getLogger("jarvis.events")

_COLORS = {
    "state": "90", "wake_heard": "36", "wake": "1;36", "record": "35", "no_speech": "33",
    "transcript": "1;32", "llm_sentence": "37", "response": "1;33", "rag": "1;34", "picture": "1;35", "error": "1;31", "info": "34", "listening": "1;36",
}
_ICONS = {
    "wake_heard": "👂 heard  ", "wake": "🔔 WAKE   ", "record": "🎙  audio  ", "no_speech": "…  silence",
    "transcript": "📝 YOU    ", "llm_sentence": "   ↳      ", "response": "🤖 JARVIS ", "rag": "📚 FACTS  ", "picture": "📷 PICTURE", "error": "❌ ERROR  ",
    "info": "ℹ  info   ", "listening": "👂 READY  ", "state": "•  state  ",
}


class EventBus:
    def __init__(self):
        self.verbose = False          # show states + streamed sentences
        self.show_heard = False       # show every word the wake detector hears (noisy)
        self.console = True
        self.jsonl: Path | None = None
        self.history: deque = deque(maxlen=300)
        self._subs: list[queue.Queue] = []
        self._lock = threading.Lock()
        self.status: dict = {"state": "starting", "level": 0, "noise": 0, "threshold": 0}
        self._color = sys.stdout.isatty()

    def configure(self, verbose: bool, jsonl: Path | None, show_heard: bool = False):
        self.verbose = verbose
        self.show_heard = show_heard
        self.jsonl = jsonl
        if jsonl:
            jsonl.parent.mkdir(parents=True, exist_ok=True)

    # -- subscribers (web page) ------------------------------------------------
    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=500)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q):
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def _publish(self, event: dict):
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass

    # -- emitting ----------------------------------------------------------------
    def level(self, level: float, noise: float, threshold: float):
        """Live mic level: web page only (too noisy for the console)."""
        self.status.update(level=round(level), noise=round(noise), threshold=round(threshold))
        self._publish({"type": "level", **self.status, "t": time.time()})

    def emit(self, etype: str, text: str = "", **data):
        event = {"type": etype, "text": text, "t": time.time(),
                 "time": datetime.now().strftime("%H:%M:%S.%f")[:-3], **data}
        if etype == "state":
            self.status["state"] = text
        else:
            self.history.append(event)
        self._publish(event)
        self._print(event)
        if self.jsonl and etype in ("wake", "transcript", "rag", "picture", "response", "no_speech", "error", "record"):
            try:
                with open(self.jsonl, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event, ensure_ascii=False) + "\n")
            except OSError:
                pass

    def _print(self, e: dict):
        if not self.console:
            return
        etype = e["type"]
        if etype == "wake_heard" and not self.show_heard:
            return
        if etype in ("state", "llm_sentence") and not self.verbose:
            return
        extra = ""
        if "seconds" in e:
            extra = f"  ({e['seconds']:.2f}s)"
        if "file" in e:
            extra += f"  [{e['file']}]"
        line = f"{e['time']} {_ICONS.get(etype, etype):10} {e['text']}{extra}"
        if self._color:
            line = f"\033[{_COLORS.get(etype, '0')}m{line}\033[0m"
        print(line, flush=True)


bus = EventBus()
