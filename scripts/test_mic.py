"""Records 4 seconds, shows the levels, plays it back and (optionally) transcribes it.

Run from the project folder:  .venv/bin/python scripts/test_mic.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from jarvis.audio import Microphone, Speaker, rms  # noqa: E402
from jarvis.config import load_config  # noqa: E402
from jarvis.stt import create_stt  # noqa: E402

cfg = load_config()
mic = Microphone(cfg.audio.input_device, cfg.audio.input_rate, cfg.audio.mic_gain)
mic.start()
print("Stay quiet for 1 second...")
time.sleep(0.2)
mic.flush()
quiet = [rms(mic.read()) for _ in range(10)]
print(f"Background noise RMS: {np.mean(quiet):.0f}")

print("Now speak for 4 seconds...")
mic.flush()
frames = []
for _ in range(40):
    f = mic.read()
    frames.append(f)
    bar = "#" * int(min(rms(f), 6000) / 100)
    print(f"{rms(f):6.0f} {bar}")
mic.stop()
audio = np.concatenate(frames)
print(f"Speech peak RMS: {max(rms(f) for f in frames):.0f}  (should be well above "
      f"{cfg.recorder.min_energy}; otherwise raise mic_gain)")

print("Playing back...")
Speaker(cfg.audio.output_device).play_pcm(audio, 16000)

print("Transcribing...")
print("Heard:", create_stt(cfg.stt).transcribe(audio) or "<nothing>")
