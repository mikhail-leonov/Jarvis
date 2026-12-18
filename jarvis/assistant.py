"""Main loop: wake phrase -> record -> speech-to-text -> LLM -> speech."""
from __future__ import annotations

import argparse
import logging
import queue
import random
import re
import signal
import sys
import threading
import time
from datetime import datetime

import requests

from .audio import Microphone, Speaker, pcm_to_wav_bytes
from .config import load_config, resolve_path
from .events import bus
from .llm import OllamaChat
from .recorder import record_command, speech_threshold
from .stt import create_stt
from .tts import SpeechQueue, create_tts
from .wakeword import WakeWordDetector

log = logging.getLogger("jarvis")

RESET_PATTERNS = re.compile(r"\b(new conversation|forget (everything|that|it)|start over|reset)\b", re.I)


# Phrases Whisper is known to invent from silence or noise
_HALLUCINATIONS = {"you", "thank you", "thanks", "thank you for watching", "thanks for watching",
                   "bye", "okay", "ok", "so", "uh", "um", "hmm", "mm", "oh", "ah", "the", "i",
                   "please subscribe", "subtitles by the amaraorg community"}


def is_noise(text: str) -> bool:
    words = re.findall(r"[a-z']+", (text or "").lower())
    return not words or " ".join(words) in _HALLUCINATIONS or (len(words) == 1 and len(words[0]) < 3)


class Jarvis:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dbg = cfg.get("debug", {})
        self.stop_event = threading.Event()
        self.injected: queue.Queue = queue.Queue()
        self.rec_dir = resolve_path(self.dbg.get("recordings_dir", "logs/recordings"))

        bus.emit("info", "loading models…")
        self.speaker = Speaker(cfg.audio.output_device)
        self.speech = SpeechQueue(create_tts(cfg.tts), self.speaker)
        self.wake = WakeWordDetector(resolve_path(cfg.wakeword.vosk_model), cfg.wakeword.phrase)
        self.stt = create_stt(cfg.stt)
        self.llm = OllamaChat(cfg.llm)
        self.mic = Microphone(cfg.audio.input_device, cfg.audio.input_rate, cfg.audio.mic_gain)
        self.stop_phrases = {p.lower() for p in cfg.assistant.stop_phrases}
        # "Take a picture and ..." (OCR / object detection)
        self.vision = None
        if cfg.get("vision", {}).get("enabled", True):
            try:
                from .vision import Vision

                self.vision = Vision(cfg.vision)
            except Exception as exc:
                log.warning("Picture commands unavailable: %s", exc)
        # Tiny RAG: your own facts, looked up before every question
        self.rag_cfg = cfg.get("rag", {})
        self.kb = None
        if self.rag_cfg.get("enabled", True):
            from .rag import KnowledgeBase, start_rag_server

            self.kb = KnowledgeBase(resolve_path(self.rag_cfg.get("folder", "knowledge")),
                                    cfg=self.rag_cfg, ollama_url=cfg.llm.url)
            if self.rag_cfg.get("server", True):
                try:
                    start_rag_server(self.kb, self.rag_cfg.get("host", "0.0.0.0"),
                                     int(self.rag_cfg.get("port", 8766)),
                                     int(self.rag_cfg.get("top_k", 3)),
                                     float(self.rag_cfg.get("min_overlap", 0.6)),
                                     float(self.rag_cfg.get("qa_overlap", 0.8)))
                except OSError as exc:
                    log.warning("Knowledge server not started: %s", exc)
        # Short "let me think" phrases, synthesized once in the background so they play instantly.
        self.fillers: list[bytes] = []
        self._last_filler = -1
        texts = list(cfg.assistant.get("fillers", [])) if cfg.assistant.get("use_fillers", True) else []
        if texts:
            threading.Thread(target=self._prepare_fillers, args=(texts,), daemon=True,
                             name="fillers").start()

    # -- helpers ---------------------------------------------------------------
    def inject(self, kind: str, text: str = ""):
        """Called by the debug page: 'wake' = pretend the wake word was heard,
        'text' = handle typed text as if it had been spoken."""
        self.injected.put((kind, text))

    def _state(self, s: str):
        bus.emit("state", s)

    def say_and_wait(self, text: str):
        self._state("speaking")
        bus.emit("response", text)
        self.mic.mute()
        self.speech.say(text)
        self.speech.wait()
        self.mic.unmute()

    def _prepare_fillers(self, texts):
        for t in texts:
            try:
                self.fillers.append(self.speech.tts.synthesize(t))
            except Exception as exc:
                log.warning("Could not prepare filler %r: %s", t, exc)
        log.debug("%d filler phrases ready", len(self.fillers))

    def _say_filler(self):
        """Fills the silence while speech-to-text and the LLM work."""
        if not self.fillers:
            return
        choices = [i for i in range(len(self.fillers)) if i != self._last_filler] or [0]
        i = random.choice(choices)
        self._last_filler = i
        self.speech.say_wav(self.fillers[i])

    def _beep(self, rising=True):
        if self.cfg.wakeword.beep:
            self.mic.mute()
            self.speaker.beep(rising=rising)
            self.mic.unmute()

    def _save_recording(self, audio) -> str | None:
        if not self.dbg.get("save_recordings", True):
            return None
        try:
            self.rec_dir.mkdir(parents=True, exist_ok=True)
            name = datetime.now().strftime("cmd-%Y%m%d-%H%M%S.wav")
            (self.rec_dir / name).write_bytes(pcm_to_wav_bytes(audio, 16000))
            keep = int(self.dbg.get("keep_recordings", 30))
            for old in sorted(self.rec_dir.glob("cmd-*.wav"))[:-keep]:
                old.unlink(missing_ok=True)
            return name
        except OSError as exc:
            log.warning("Could not save recording: %s", exc)
            return None

    # -- one interaction ---------------------------------------------------------
    def handle(self, text: str):
        normalized = re.sub(r"[^\w\s']", "", text.lower()).strip()
        if normalized in self.stop_phrases:
            self.say_and_wait("Okay.")
            return False
        if RESET_PATTERNS.search(normalized):
            self.llm.reset()
            self.say_and_wait("Okay, I've cleared our conversation.")
            return False

        if self.vision is not None:
            from .vision import parse_command

            mode = parse_command(text)
            if mode:
                return self._picture(mode)

        self._state("thinking")
        self.mic.mute()
        t0 = time.time()
        context = []
        if self.kb is not None:
            try:
                hits = self.kb.search(text, int(self.rag_cfg.get("top_k", 3)),
                                      float(self.rag_cfg.get("min_overlap", 0.6)),
                                     float(self.rag_cfg.get("qa_overlap", 0.8)))
            except Exception as exc:
                bus.emit("error", f"knowledge base: {exc}")
                hits = []
            context = [h["text"] for h in hits]
            if hits:
                bus.emit("rag", " | ".join(f'{h["text"]} ({h["mode"]} {h["score"]})'.replace("\n", " ")
                                           for h in hits),
                         seconds=time.time() - t0, scores=[h["score"] for h in hits])
            else:
                bus.emit("rag", f"nothing found ({self.kb.mode} search)", seconds=time.time() - t0)
            # A matching Q/A entry has the highest priority: answer with it directly,
            # word for word, without asking the LLM (which might "know better").
            qa = next((h for h in hits if h.get("answer")), None)
            if qa and self.rag_cfg.get("direct_answer", True):
                answer = qa["answer"]
                self._state("speaking")
                self.speech.say(answer)
                bus.emit("response", answer, seconds=time.time() - t0, first=time.time() - t0,
                         model="knowledge base")
                self.llm.remember(text, answer)
                self.speech.wait()
                self.mic.unmute()
                return True
        first = None
        parts = []
        try:
            for sentence in self.llm.stream_sentences(text, context):
                if first is None:
                    first = time.time() - t0
                    self._state("speaking")
                bus.emit("llm_sentence", sentence)
                parts.append(sentence)
                self.speech.say(sentence)
            bus.emit("response", " ".join(parts) or "<empty answer>", seconds=time.time() - t0,
                     first=first or 0.0, model=self.llm.model)
        except Exception as exc:
            bus.emit("error", f"LLM: {exc}")
            self.speech.say("Sorry, my language model isn't responding right now.")
        self.speech.wait()
        self.mic.unmute()
        return True

    def _picture(self, mode: str) -> bool:
        self._state("looking")
        self.mic.mute()
        try:
            r = self.vision.run(mode)
            bus.emit("picture", r["say"], seconds=r["seconds"], picture=r["file"],
                     objects=r["objects"], ocr=r["text"], mode=mode)
            answer = r["say"]
        except Exception as exc:
            bus.emit("error", f"picture: {exc}")
            answer = "Sorry, I couldn't take a picture."
        self._state("speaking")
        self.speech.say(answer)
        bus.emit("response", answer, model="camera")
        self.llm.remember("(asked to take a picture)", answer)
        self.speech.wait()
        self.mic.unmute()
        return True

    def listen_and_handle(self, follow_up: bool = False) -> bool:
        """Records one question and answers it. Returns True if it was answered."""
        self._beep(rising=True)
        self._state("listening for a follow-up" if follow_up else "recording")
        t0 = time.time()
        rcfg = self.cfg.recorder
        if follow_up:
            rcfg = type(rcfg)(rcfg)
            rcfg["start_timeout"] = float(self.cfg.assistant.get("follow_up_seconds", 0))
        audio = record_command(self.mic, self.wake.noise_floor, rcfg)
        if audio is None:
            return False  # nothing said: quietly go back to waiting (no extra beep)
        name = self._save_recording(audio)
        bus.emit("record", f"captured {len(audio) / 16000:.1f} s of speech", seconds=time.time() - t0,
                 file=name)

        self._state("transcribing")
        self.mic.mute()  # stays muted through the answer
        t0 = time.time()
        try:
            text = self.stt.transcribe(audio)
        except Exception as exc:
            bus.emit("error", f"speech-to-text: {exc}")
            text = ""
        if is_noise(text):
            # Background noise, a click, or Whisper "hearing" words in silence: ignore it
            # silently instead of answering something nobody said.
            bus.emit("no_speech", f"ignored: no real words recognised ({text!r})", file=name)
            self.mic.unmute()
            return False
        bus.emit("transcript", text, seconds=time.time() - t0, file=name)
        normalized = re.sub(r"[^\w\s']", "", text.lower()).strip()
        if normalized not in self.stop_phrases and not RESET_PATTERNS.search(normalized):
            self._say_filler()  # "Hmm..." only for a real question, while the LLM thinks
        return self.handle(text)

    def conversation(self, answered: bool):
        """After an answer, keep listening for a follow-up question (no wake word needed)
        until you stop talking for follow_up_seconds."""
        if float(self.cfg.assistant.get("follow_up_seconds", 0)) <= 0:
            return
        while answered and not self.stop_event.is_set():
            answered = self.listen_and_handle(follow_up=True)

    # -- main loop -------------------------------------------------------------
    def run(self):
        self._state("starting")
        self.llm.wait_until_ready()
        threading.Thread(target=self.llm.warm_up, daemon=True).start()
        self.mic.start()
        if self.cfg.assistant.greeting:
            self.say_and_wait(self.cfg.assistant.greeting)
        bus.emit("info", f"ready - say \"{self.cfg.wakeword.phrase}\"")

        threshold = lambda nf: speech_threshold(nf, self.cfg.recorder)  # noqa: E731
        while not self.stop_event.is_set():
            self._state("waiting")
            bus.emit("listening", f"listening for \"{self.cfg.wakeword.phrase}\" ...")
            result = self.wake.wait(self.mic, self.stop_event,
                                    interrupt=lambda: not self.injected.empty(), threshold_fn=threshold)
            if result is None:
                break
            try:
                if result == "interrupt":
                    kind, text = self.injected.get_nowait()
                    if kind == "wake":
                        bus.emit("wake", "wake simulated from debug page")
                        self.conversation(self.listen_and_handle())
                    else:
                        bus.emit("wake", "typed question from debug page")
                        bus.emit("transcript", text, typed=True)
                        self.handle(text)
                else:
                    self.conversation(self.listen_and_handle())
            except queue.Empty:
                pass
            except Exception as exc:  # keep running whatever happens
                log.exception("Unexpected error")
                bus.emit("error", str(exc))
                self.mic.unmute()

        self.shutdown()

    def shutdown(self):
        self._state("offline")
        bus.emit("info", "shutting down")
        self.speaker.stop()
        try:
            self.mic.stop()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser(description="Jarvis offline voice assistant")
    parser.add_argument("-c", "--config", help="path to config.toml")
    parser.add_argument("--text", action="store_true", help="type questions instead of speaking (test LLM + TTS)")
    parser.add_argument("--debug", action="store_true",
                        help="verbose console: show what the wake detector hears, states, sentences")
    parser.add_argument("--no-web", action="store_true", help="do not start the debug web page")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dbg = cfg.get("debug", {})
    verbose = args.debug or bool(dbg.get("verbose", False))
    logging.basicConfig(
        level=logging.DEBUG if args.debug else getattr(logging, str(cfg.assistant.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("urllib3", "faster_whisper", "httpx", "httpcore", "huggingface_hub", "piper",
                  "piper_tts", "filelock", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    bus.configure(verbose=verbose,
                  jsonl=resolve_path(dbg.get("conversation_log", "logs/conversations.jsonl"))
                  if dbg.get("log_conversations", True) else None,
                  show_heard=bool(dbg.get("show_heard", False)))

    from .preflight import PreflightError, run_all

    try:
        run_all(cfg, devices=not args.text)
    except (PreflightError, requests.RequestException, OSError) as exc:
        bus.emit("error", f"startup check failed: {exc}")
        log.error("Startup check failed: %s", exc)
        sys.exit(1)

    if args.text:
        speech = SpeechQueue(create_tts(cfg.tts), Speaker(cfg.audio.output_device))
        llm = OllamaChat(cfg.llm)
        llm.wait_until_ready()
        while True:
            try:
                q = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q:
                t0 = time.time()
                for s in llm.stream_sentences(q):
                    print(f"Jarvis> {s}   ({time.time() - t0:.1f}s)")
                    speech.say(s)
                speech.wait()
        return

    jarvis = Jarvis(cfg)
    if dbg.get("web", True) and not args.no_web:
        from .webdebug import start_web_debug

        start_web_debug(jarvis, dbg.get("web_host", "0.0.0.0"), int(dbg.get("web_port", 8765)), jarvis.rec_dir)

    def _stop(*_):
        jarvis.stop_event.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    jarvis.run()


if __name__ == "__main__":
    main()
