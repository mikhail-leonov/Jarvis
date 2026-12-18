"""Startup checks: the C270 mic and USB speaker are plugged in, and every model is
downloaded (Vosk wake word, Piper voice, Whisper, Ollama LLM). Anything missing is
downloaded here, so Jarvis also repairs itself at boot."""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import requests

from .audio import list_playback_cards, pick_output_device
from .config import resolve_path
from .events import bus

log = logging.getLogger("jarvis.preflight")

VOSK_BASE = "https://alphacephei.com/vosk/models"
PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


class PreflightError(RuntimeError):
    pass


# -- downloads -------------------------------------------------------------------
def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    log.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=(10, 120)) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done, last = 0, 0
        with open(part, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
                done += len(chunk)
                if total and done * 10 // total > last:
                    last = done * 10 // total
                    log.info("  %s: %d%%", dest.name, last * 10)
    part.replace(dest)


def ensure_vosk(model_dir: Path) -> None:
    if (model_dir / "am" / "final.mdl").exists():
        log.info("✓ Wake-word model: %s", model_dir.name)
        return
    bus.emit("info", f"downloading wake-word model {model_dir.name}")
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "vosk.zip"
        _download(f"{VOSK_BASE}/{model_dir.name}.zip", zpath)
        shutil.rmtree(model_dir, ignore_errors=True)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(model_dir.parent)
    if not (model_dir / "am" / "final.mdl").exists():
        raise PreflightError(f"Wake-word model download did not produce {model_dir}")
    log.info("✓ Wake-word model downloaded: %s", model_dir.name)


def ensure_piper(onnx: Path) -> None:
    # Voice names look like en_GB-alan-medium -> en/en_GB/alan/medium/
    m = re.match(r"^(([a-z]{2})_[A-Z]{2})-(.+)-([a-z_]+)$", onnx.stem)
    for f in (onnx, onnx.with_name(onnx.name + ".json")):
        if f.exists() and f.stat().st_size > 0:
            continue
        if not m:
            raise PreflightError(f"Piper voice file missing: {f} (download it from {PIPER_BASE})")
        locale, lang, name, quality = m.group(1), m.group(2), m.group(3), m.group(4)
        bus.emit("info", f"downloading voice {f.name}")
        _download(f"{PIPER_BASE}/{lang}/{locale}/{name}/{quality}/{f.name}", f)
    log.info("✓ Piper voice: %s", onnx.stem)


def ensure_whisper(model: str) -> None:
    """faster-whisper keeps models in models/whisper; download now if missing."""
    from faster_whisper import download_model

    root = resolve_path("models/whisper")
    try:
        download_model(model, cache_dir=str(root), local_files_only=True)
        log.info("✓ Whisper model: %s", model)
    except Exception:
        bus.emit("info", f"downloading speech-to-text model {model}")
        download_model(model, cache_dir=str(root))
        log.info("✓ Whisper model downloaded: %s", model)


def ensure_ollama_model(url: str, model: str, wait: float = 300) -> None:
    url = url.rstrip("/")
    deadline = time.time() + wait
    while True:
        try:
            tags = requests.get(f"{url}/api/tags", timeout=5).json()
            break
        except requests.RequestException:
            if time.time() > deadline:
                raise PreflightError(f"Ollama is not running at {url} (start it: sudo systemctl start ollama)")
            log.info("Waiting for Ollama at %s ...", url)
            time.sleep(3)
    names = {m["name"] for m in tags.get("models", [])}
    if model in names or f"{model}:latest" in names:
        log.info("✓ LLM: %s", model)
        return
    bus.emit("info", f"downloading LLM {model} (several minutes)")
    last = -1
    with requests.post(f"{url}/api/pull", json={"model": model, "stream": True}, stream=True,
                       timeout=(10, 600)) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            msg = json.loads(line)
            if "error" in msg:
                raise PreflightError(f"ollama pull {model}: {msg['error']}")
            total, done = msg.get("total"), msg.get("completed")
            if total and done:
                pct = done * 10 // total
                if pct != last:
                    last = pct
                    log.info("  %s: %d%%", model, pct * 10)
    log.info("✓ LLM downloaded: %s", model)


# -- devices -----------------------------------------------------------------------
def _capture_cards() -> str:
    try:
        return subprocess.run(["arecord", "-l"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def check_devices(cfg, wait: float = 60) -> None:
    """Waits (USB devices can appear late at boot), then fails with a clear message."""
    want_mic = str(cfg.audio.input_device or "").strip()
    want_out = str(cfg.audio.output_device or "").strip()
    out_card = re.search(r"CARD=([^,]+)", want_out)
    deadline = time.time() + wait
    warned = False
    while True:
        mics = _capture_cards()
        cards = list_playback_cards()
        mic_ok = (not want_mic or want_mic.isdigit()
                  or want_mic.lower() in mics.lower()
                  or (want_mic.upper() == "C270" and "0x825" in mics))
        if out_card:
            spk_ok = any(c == out_card.group(1) for c, _ in cards)
        else:
            spk_ok = bool(pick_output_device())  # a USB speaker or the 3.5 mm jack
        if mic_ok and spk_ok:
            break
        if time.time() > deadline:
            problems = []
            seen_mics = ", ".join(re.findall(r"\[([^\]]+)\], device", mics)) or "none"
            seen_out = ", ".join(c for c, _ in cards) or "none"
            if not mic_ok:
                problems.append(f"microphone '{want_mic}' not found. Plug in the C270 webcam. "
                                f"Microphones seen: {seen_mics}")
            if not spk_ok:
                problems.append(f"speaker {want_out or '(USB)'} not found. Plug in the Waveshare "
                                f"USB sound card. Speakers seen: {seen_out}")
            raise PreflightError("; ".join(problems))
        if not warned:
            log.warning("Waiting up to %.0fs for the %s to be plugged in ...", wait,
                        " and ".join(x for x, ok in (("microphone", mic_ok), ("speaker", spk_ok)) if not ok))
            warned = True
        time.sleep(2)
    log.info("✓ Microphone: %s", want_mic or "system default")
    log.info("✓ Speaker: %s", want_out or pick_output_device() or "system default")


def ensure_detector(model_dir: Path) -> None:
    if (model_dir / "detect.tflite").exists() and (model_dir / "labelmap.txt").exists():
        log.info("✓ Object detector: %s", model_dir.name)
        return
    from .vision import DETECTOR_URL

    bus.emit("info", "downloading object detector (3 MB)")
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "detector.zip"
        _download(DETECTOR_URL, zpath)
        model_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as z:
            for name in ("detect.tflite", "labelmap.txt"):
                (model_dir / name).write_bytes(z.read(name))
    log.info("✓ Object detector downloaded")


def check_vision(cfg) -> None:
    """Pictures are optional: problems here are warnings, Jarvis still starts."""
    vis = cfg.get("vision", {})
    if not vis.get("enabled", True):
        return
    try:
        ensure_detector(resolve_path(vis.get("detector_dir", "models/detector")))
    except Exception as exc:
        log.warning("Object detector unavailable (%s); 'what do you see' won't work", exc)
    if shutil.which("tesseract"):
        log.info("✓ Text reading: tesseract")
    else:
        log.warning("tesseract-ocr is not installed; 'read it' pictures won't work (sudo apt install tesseract-ocr)")
    from .vision import find_camera

    cam = vis.get("camera", "") or find_camera()
    if cam == 0 and not Path("/dev/video0").exists():
        log.warning("No webcam video device found; picture commands won't work until it's plugged in")
    else:
        log.info("✓ Camera: %s", cam if cam != 0 else "/dev/video0")


def run_all(cfg, devices: bool = True) -> None:
    bus.emit("info", "checking devices and models")
    if devices:
        check_devices(cfg)
    ensure_vosk(resolve_path(cfg.wakeword.vosk_model))
    if cfg.stt.engine.lower() == "vosk":
        ensure_vosk(resolve_path(cfg.stt.vosk_model))
    else:
        ensure_whisper(cfg.stt.whisper_model)
    if cfg.tts.engine.lower() == "piper":
        ensure_piper(resolve_path(cfg.tts.piper_voice))
    ensure_ollama_model(cfg.llm.url, cfg.llm.model)
    check_vision(cfg)
    rag = cfg.get("rag", {})
    if rag.get("enabled", True) and rag.get("vector_db", True):
        try:  # embedding model for the knowledge vector DB (key-word search works without it)
            ensure_ollama_model(cfg.llm.url, rag.get("embed_model", "all-minilm"))
        except Exception as exc:
            log.warning("Embedding model unavailable (%s); knowledge search will use key words", exc)
