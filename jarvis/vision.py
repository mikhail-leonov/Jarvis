"""'Take a picture and ...' commands: grab a frame from the C270 webcam, then
  * read the text in it (OCR with Tesseract), or
  * name the objects in view (SSD MobileNet COCO detector, TFLite, ~4 MB, ~0.2 s on a Pi 4).
The microphone is a separate audio device, so taking a picture doesn't disturb it.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import resolve_path

log = logging.getLogger("jarvis.vision")

DETECTOR_URL = ("https://storage.googleapis.com/download.tensorflow.org/models/tflite/"
                "coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip")

# "take a picture and read it", "take a photo and tell me what you see", "Jarvis, snapshot" ...
_PICTURE = re.compile(r"\b(take|make|snap|grab|shoot)\b.{0,15}\b(picture|photo|photograph|snapshot|"
                      r"image|pic|shot|look)\b|\bsnapshot\b|\btake a look\b|\bwhat do you see\b|"
                      r"\bwhat can you see\b|\bread (this|that|it)\b", re.I)
_READ = re.compile(r"\b(read|text|says?|written|writing|words?|label|note|sign)\b", re.I)
_OBJECTS = re.compile(r"\b(objects?|things?|see|in front|around|who|anyone|anybody|what(?:'s| is) (?:there|here|in it)|"
                      r"what(?:'s| is) in (?:the )?(?:picture|photo|room|view))\b", re.I)


def parse_command(text: str) -> str | None:
    """Returns 'read', 'objects' or 'both' for a picture command, else None."""
    if not _PICTURE.search(text or ""):
        return None
    wants_read = bool(_READ.search(text))
    wants_objects = bool(_OBJECTS.search(text))
    if wants_read and not wants_objects:
        return "read"
    if wants_objects and not wants_read:
        return "objects"
    return "both"


# -- camera ----------------------------------------------------------------------
def find_camera(name_hint: str = "C270") -> str | int:
    """/dev/videoN of the webcam whose name contains name_hint (first capture node)."""
    for d in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:] or 0)):
        try:
            name = (d / "name").read_text().strip()
            index = int((d / "index").read_text().strip()) if (d / "index").exists() else 0
        except OSError:
            continue
        if name_hint.lower() in name.lower() and index == 0:
            return f"/dev/{d.name}"
    return 0


def capture(device: str | int = "", width: int = 1280, height: int = 720, warmup: int = 8) -> np.ndarray:
    """One BGR frame. The camera is opened only for the picture and released after."""
    import cv2

    dev = device if device not in ("", None) else find_camera()
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"camera {dev} could not be opened (is the webcam plugged in?)")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        frame = None
        for _ in range(max(1, warmup)):  # let auto-exposure settle
            ok, f = cap.read()
            if ok:
                frame = f
        if frame is None:
            raise RuntimeError(f"camera {dev} returned no picture")
        return frame
    finally:
        cap.release()


# -- OCR ---------------------------------------------------------------------------
def read_text(img: np.ndarray, lang: str = "eng") -> str:
    import cv2

    exe = shutil.which("tesseract")
    if not exe:
        raise RuntimeError("tesseract is not installed (sudo apt install tesseract-ocr)")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if gray.shape[1] < 1600:  # OCR likes bigger letters
        gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    ok, png = cv2.imencode(".png", gray)
    out = subprocess.run([exe, "stdin", "stdout", "-l", lang, "--psm", "3"], input=png.tobytes(),
                         capture_output=True, timeout=60)
    text = out.stdout.decode("utf-8", "replace")
    # keep lines that look like words, not OCR noise
    lines = []
    for ln in text.splitlines():
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'.,:-]*", ln)
        if sum(len(w) >= 2 for w in words) >= 1 and sum(c.isalnum() for c in ln) >= 0.6 * len(ln.strip() or "x"):
            lines.append(" ".join(ln.split()))
    return "\n".join(lines).strip()


# -- object detection ------------------------------------------------------------------
class ObjectDetector:
    def __init__(self, model_dir: Path, min_score: float = 0.5):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tflite_runtime.interpreter import Interpreter  # older package name
        self.min_score = min_score
        self.interp = Interpreter(model_path=str(model_dir / "detect.tflite"), num_threads=4)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.outs = self.interp.get_output_details()
        self.labels = [ln.strip() for ln in (model_dir / "labelmap.txt").read_text().splitlines()]
        if self.labels and self.labels[0] == "???":
            self.labels = self.labels[1:]

    def detect(self, img: np.ndarray) -> list[dict]:
        import cv2

        h, w = self.inp["shape"][1:3]
        rgb = cv2.cvtColor(cv2.resize(img, (w, h)), cv2.COLOR_BGR2RGB)
        self.interp.set_tensor(self.inp["index"], np.expand_dims(rgb, 0).astype(self.inp["dtype"]))
        self.interp.invoke()
        boxes, classes, scores = (self.interp.get_tensor(self.outs[i]["index"])[0] for i in range(3))
        found = []
        for box, cls, score in zip(boxes, classes, scores):
            if score >= self.min_score and 0 <= int(cls) < len(self.labels):
                found.append({"label": self.labels[int(cls)], "score": float(score),
                              "box": [float(v) for v in box]})  # ymin, xmin, ymax, xmax (0-1)
        return found


def annotate(img: np.ndarray, objects: list[dict]) -> np.ndarray:
    import cv2

    out = img.copy()
    H, W = out.shape[:2]
    for o in objects:
        y1, x1, y2, x2 = o["box"]
        p1, p2 = (int(x1 * W), int(y1 * H)), (int(x2 * W), int(y2 * H))
        cv2.rectangle(out, p1, p2, (0, 200, 255), 2)
        cv2.putText(out, f'{o["label"]} {o["score"]:.0%}', (p1[0] + 4, max(18, p1[1] + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    return out


# -- spoken summaries ---------------------------------------------------------------
def _plural(word: str, n: int) -> str:
    if n == 1:
        return ("an " if word[0] in "aeiou" else "a ") + word
    irregular = {"person": "people", "mouse": "mice", "knife": "knives", "sheep": "sheep", "skis": "skis"}
    return f"{n} " + irregular.get(word, word + ("es" if word.endswith(("s", "sh", "ch")) else "s"))


def describe_objects(objects: list[dict]) -> str:
    if not objects:
        return "I don't recognise anything in particular."
    counts: dict[str, int] = {}
    for o in sorted(objects, key=lambda o: -o["score"]):
        counts[o["label"]] = counts.get(o["label"], 0) + 1
    parts = [_plural(k, v) for k, v in list(counts.items())[:5]]
    listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return f"I can see {listed}."


def describe_text(text: str, max_words: int = 30) -> str:
    if not text:
        return "I can't make out any text."
    words = text.split()
    said = " ".join(words[:max_words]) + ("..." if len(words) > max_words else "")
    return f"It says: {said}"


# -- the command -----------------------------------------------------------------------
class Vision:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.dir = resolve_path(cfg.get("pictures_dir", "logs/pictures"))
        self.keep = int(cfg.get("keep_pictures", 30))
        self.detector = None
        self.detector_error = ""
        try:
            self.detector = ObjectDetector(resolve_path(cfg.get("detector_dir", "models/detector")),
                                           float(cfg.get("min_score", 0.5)))
        except Exception as exc:
            self.detector_error = str(exc)
            log.warning("Object detection unavailable: %s", exc)

    def run(self, mode: str) -> dict:
        """mode: 'read', 'objects' or 'both'. Returns {'say', 'file', 'text', 'objects', 'seconds'}."""
        t0 = time.time()
        img = capture(self.cfg.get("camera", ""), int(self.cfg.get("width", 1280)),
                      int(self.cfg.get("height", 720)))
        objects, text, say = [], "", []
        if mode in ("objects", "both"):
            if self.detector:
                objects = self.detector.detect(img)
                say.append(describe_objects(objects))
            else:
                say.append("I can't recognise objects right now.")
        if mode in ("read", "both"):
            text = read_text(img, self.cfg.get("ocr_language", "eng"))
            if mode == "read" or text:
                say.append(describe_text(text))
        name = self._save(annotate(img, objects) if objects else img)
        return {"say": " ".join(say), "file": name, "text": text,
                "objects": [f'{o["label"]} {o["score"]:.0%}' for o in objects], "seconds": time.time() - t0}

    def _save(self, img) -> str | None:
        import cv2

        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            name = datetime.now().strftime("pic-%Y%m%d-%H%M%S-%f")[:-3] + ".jpg"
            cv2.imwrite(str(self.dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            for old in sorted(self.dir.glob("pic-*.jpg"))[:-self.keep]:
                old.unlink(missing_ok=True)
            return name
        except Exception as exc:
            log.warning("Could not save picture: %s", exc)
            return None
