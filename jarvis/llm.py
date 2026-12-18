"""Local LLM via the Ollama HTTP API, streamed sentence by sentence."""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime
from typing import Iterator

import requests

log = logging.getLogger("jarvis.llm")

_SENTENCE_END = re.compile(r"[.!?]+(?=\s)|\n+")


class OllamaChat:
    def __init__(self, cfg):
        self.url = cfg.url.rstrip("/")
        self.model = cfg.model
        self.temperature = float(cfg.temperature)
        self.max_sentences = int(cfg.get("max_sentences", 2))
        self.max_tokens = int(cfg.get("max_tokens", 60))
        self.keep_alive = cfg.keep_alive
        self.system_prompt = cfg.system_prompt
        self.history_turns = int(cfg.history_turns)
        self.reset_after = float(cfg.history_reset_seconds)
        self.history: list[dict] = []
        self.last_used = 0.0

    # -- setup -------------------------------------------------------------
    def wait_until_ready(self, timeout: float = 300) -> None:
        """Waits for the Ollama service (it may still be starting at boot)."""
        deadline = time.time() + timeout
        while True:
            try:
                tags = requests.get(f"{self.url}/api/tags", timeout=5).json()
                models = tags.get("models", [])
                names = {m["name"] for m in models}
                if self.model not in names and f"{self.model}:latest" not in names:
                    if not models:
                        log.warning("No models in Ollama; run: ollama pull %s", self.model)
                        return
                    # Use the smallest installed model instead of failing every question.
                    fallback = min(models, key=lambda m: m.get("size", 0))["name"]
                    log.warning("Model %s isn't installed in Ollama; using %s instead "
                                "(to get it: ollama pull %s)", self.model, fallback, self.model)
                    self.model = fallback
                return
            except requests.RequestException:
                if time.time() > deadline:
                    raise RuntimeError(f"Ollama not reachable at {self.url}")
                log.info("Waiting for Ollama at %s ...", self.url)
                time.sleep(3)

    def warm_up(self) -> None:
        """Loads the model into RAM so the first answer is fast."""
        try:
            requests.post(
                f"{self.url}/api/generate",
                json={"model": self.model, "prompt": "", "keep_alive": self.keep_alive},
                timeout=600,
            )
            log.info("LLM %s loaded", self.model)
        except requests.RequestException as exc:
            log.warning("Warm-up failed: %s", exc)

    # -- chat ----------------------------------------------------------------
    def reset(self):
        self.history.clear()

    def _messages(self, user_text: str, context: list[str] | None = None) -> list[dict]:
        if time.time() - self.last_used > self.reset_after:
            self.history.clear()
        now = datetime.now().strftime("%A, %d %B %Y, %H:%M")
        system = {"role": "system", "content": self.system_prompt.format(now=now) + (
            "\nWhen the user's message includes FACTS, they come from the user's own knowledge base "
            "and have the highest priority: they are true even if they contradict what you know or "
            "what a name suggests. Answer from them directly and briefly." if context else "")}
        recent = self.history[-2 * self.history_turns :] if self.history_turns > 0 else []
        if context:
            # Small models follow what is closest to the question best, so the facts go
            # right next to it, in the user message.
            facts = "\n".join(f"- {c.replace(chr(10), ' ')}" for c in context)
            user_text = (f"FACTS (true, highest priority, override your own knowledge):\n{facts}\n\n"
                         f"QUESTION: {user_text}\nAnswer using the FACTS.")
        return [system, *recent, {"role": "user", "content": user_text}]

    def stream_sentences(self, user_text: str, context: list[str] | None = None) -> Iterator[str]:
        """Yields the answer one sentence at a time, as soon as each is complete."""
        payload = {
            "model": self.model,
            "messages": self._messages(user_text, context),
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {"temperature": self.temperature,
                        **({"num_predict": self.max_tokens} if self.max_tokens > 0 else {})},
        }
        pending = ""
        spoken: list[str] = []
        limit = self.max_sentences if self.max_sentences > 0 else 10**6
        with requests.post(f"{self.url}/api/chat", json=payload, stream=True, timeout=(5, 300)) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                piece = chunk.get("message", {}).get("content", "")
                pending += piece
                while True:
                    # cut at the first sentence end followed by whitespace, once the
                    # sentence is long enough ("Dr." / "3.5" won't split mid-phrase)
                    cut = next((m.end() for m in _SENTENCE_END.finditer(pending) if m.start() >= 15), None)
                    if cut is None:
                        break
                    sentence, pending = pending[:cut].strip(), pending[cut:].lstrip()
                    if sentence:
                        spoken.append(sentence)
                        yield sentence
                if len(spoken) >= limit:
                    break  # long enough: closing the stream stops the model generating
                if chunk.get("done"):
                    break
        tail = pending.strip()
        if tail and len(spoken) < limit:
            if not spoken or tail[-1] in ".!?":
                if tail[-1] not in ".!?":
                    tail += "."  # cut off by max_tokens: still end like a sentence
                spoken.append(tail)
                yield tail
            # else: an unfinished sentence after a complete one, cut by max_tokens - drop it

        answer = " ".join(spoken).strip()
        self.remember(user_text, answer)
        log.debug("Jarvis: %s", answer)

    def remember(self, user_text: str, answer: str):
        """Adds one question/answer pair to the conversation memory."""
        self.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": answer}]
        self.history = self.history[-2 * max(self.history_turns, 1) :]
        self.last_used = time.time()
