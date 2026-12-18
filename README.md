# Jarvis — offline voice assistant for Raspberry Pi

Say **"Jarvis"** → beep → ask your question → Jarvis answers out loud.
Everything runs locally on the Pi. It needs the internet only once, during install.

```
mic ──► wake phrase (Vosk, grammar-limited) ──► record until silence
    ──► speech-to-text (faster-whisper base.en) ──► local LLM (Ollama, streamed)
    ──► text-to-speech (Piper neural voice, sentence by sentence) ──► speaker
```

## Hardware
* Raspberry Pi 4 or 5 (2 GB is the minimum; 4 GB or more is recommended)
* **64-bit** Raspberry Pi OS or Debian (Bookworm or Trixie), Lite or Desktop
* A USB microphone (a USB webcam's built-in mic works) and a speaker (3.5 mm jack, USB or HDMI)

## Install on a fresh Pi
From Windows (PowerShell), copy the folder to the Pi:
```powershell
scp -r .\jarvis-assistant jarvis@192.168.1.205:~/
```
Then on the Pi:
```bash
cd ~/jarvis-assistant
chmod +x install.sh run.sh
./install.sh
```
`install.sh` is safe to run again at any time. Each step checks first and skips work that's already done:

1. Checks that the OS is 64-bit and the Pi is online, and detects the Pi model and RAM
2. Picks models to fit the hardware. On a **Pi 4** it uses the `qwen2.5:0.5b` LLM and `tiny.en` speech-to-text; on a **Pi 5** it uses `qwen2.5:1.5b` and `base.en`. The choices are saved to `config.local.toml`, together with the microphone and speaker it found. That file overrides `config.toml` and isn't in the zip, so copying a new version over the folder keeps your settings.
3. Installs any missing apt packages (PortAudio, ALSA tools, eSpeak NG and so on)
4. Adds your user to the `audio` group
5. Increases swap to 2 GB on boards with less than 6 GB of RAM
6. Creates the Python venv and installs the packages. It reinstalls only when `requirements.txt` changes.
7. Downloads the wake-word model, the Piper voice and the Whisper model, if they're missing
8. Installs Ollama, enables it at boot and pulls the LLM, if missing
9. **Sets up autostart**: a systemd user service that runs `run.sh --service`, plus *linger*, so it starts at boot without anyone logging in

Options:
```bash
LLM_MODEL=llama3.2:1b ./install.sh     # use a different LLM
WHISPER_MODEL=base.en ./install.sh     # use a different speech-to-text model
./install.sh --no-autostart            # install without autostart
./install.sh --uninstall-service       # remove autostart
```

## Starting and stopping: `run.sh`
`run.sh` starts Jarvis **only if it isn't already running**. It holds a lock file, so two copies can't fight over the microphone.

| Command | What it does |
|---|---|
| `./run.sh` | Starts in the foreground (Ctrl+C stops it) |
| `./run.sh --background` | Starts detached and logs to `logs/jarvis.log` |
| `./run.sh status` | Shows whether Jarvis is running |
| `./run.sh stop` | Stops Jarvis, whether it was started by the service or by hand |
| `./run.sh debug` | Runs in the terminal with verbose output (see Debugging) |
| `./run.sh logs` | Follows the live output |
| `./run.sh enable` / `disable` | Turns starting at boot on or off. Every `./run.sh` start checks autostart and repairs it. |
| `./run.sh --service` | Used by autostart. If you started a copy by hand, it waits for that copy to stop. |

Other useful commands:

| Task | Command |
|---|---|
| Live service logs | `journalctl --user -u jarvis -f` |
| Restart after editing `config.toml` | `systemctl --user restart jarvis` |
| Disable or enable autostart | `systemctl --user disable jarvis` / `systemctl --user enable jarvis` |
| Test the mic, playback and STT | `.venv/bin/python scripts/test_mic.py` |
| Type questions instead of speaking | `.venv/bin/python -m jarvis --text` |
| List audio devices | `.venv/bin/python scripts/list_devices.py` |

Voice commands built in: **"stop" / "cancel" / "never mind"** cancels, and
**"new conversation" / "forget everything"** clears the conversation memory.
Jarvis remembers the last 6 exchanges and forgets them after 5 minutes of silence.

## Debugging: see what Jarvis hears, transcribes and answers

### 1. Live debug page (easiest)
While Jarvis is running, open this address in a browser on your PC or phone:

**http://192.168.1.205:8765**

| Section | What it shows |
|---|---|
| State badge | waiting / recording / transcribing / thinking / speaking |
| Mic meter | The live mic level, the background noise (grey mark) and the speech threshold (red mark). Your voice should go well past the red mark. |
| HEARD | What the wake detector thinks it hears, word by word. Use it to tune `mic_gain` and the wake phrase. |
| WAKE | The wake phrase was detected |
| AUDIO | The recording of your command. ▶ plays exactly what Jarvis heard. |
| YOU SAID | The speech-to-text result and how long it took |
| JARVIS | The full LLM answer, the total time and the time until the first words |
| NO SPEECH / ERROR | Why a command was dropped, or what failed |

Buttons: **Simulate wake** skips the wake word and starts recording. **Ask** sends typed text, which skips the mic and speech-to-text. 🧹 clears the conversation memory. These let you find out which stage is failing.

### 2. In the terminal
```bash
./run.sh debug   # pauses the autostart service, runs with full output, restarts the service on Ctrl+C
./run.sh logs    # follows the output of the running service without stopping it
```
Example `./run.sh debug` output:
```
17:09:05.578 🔔 WAKE     wake phrase detected: "jarvis"
17:09:08.493 🎙  audio   captured 2.7 s of speech  (2.86s)  [cmd-20261217-170908.wav]
17:09:09.120 📝 YOU      What time is it?  (0.63s)
17:09:10.750 🤖 JARVIS   It is a quarter past five.  (1.62s)
```

### 3. Files
* `logs/conversations.jsonl` holds every wake, transcript and answer, with timestamps
* `logs/recordings/*.wav` holds the last 30 command recordings (copy them to your PC with `scp`)

Settings are in the `[debug]` section of `config.toml`. The page has no password, so it's only meant for your home network. To turn it off, set `web = false`.

## Configuration (`config.toml`)
* **LLM model**: `[llm] model`. Choose by RAM:
  * 8 GB: `qwen2.5:1.5b` (default, fast) or `llama3.2:3b` (smarter, slower)
  * 4 GB: `qwen2.5:0.5b` or `llama3.2:1b`

  After changing it, run `ollama pull <model>`.
* **Personality**: `[llm] system_prompt`
* **Wake phrase**: `[wakeword] phrase`. Use plain English words.
* **STT speed vs accuracy**: `[stt] whisper_model` = `tiny.en` / `base.en` / `small.en`, or set `engine = "vosk"` for the lightest option.
* **Voice**: any Piper voice from https://huggingface.co/rhasspy/piper-voices. Put the `.onnx` file and its `.onnx.json` file in `models/piper/` and set `[tts] piper_voice`.
* **Audio devices**: `[audio] input_device`, `output_device`, `mic_gain`

## Voice

Jarvis speaks with the Piper `en_GB-alan-medium` British male voice. Tune it in `[tts]` in `config.toml`: `length_scale` (speed), `pitch` (lower = deeper) and `effect` (light reverb, 0 = off). Other voices are listed there too.

## Knowledge base (tiny RAG)

Before answering, Jarvis searches your own facts and gives any match to the LLM, so it can answer things it couldn't know. Facts are held in a tiny vector database: SQLite with the `sqlite-vec` extension (one file, `knowledge/.vectors.db`), with embeddings from Ollama's 46 MB `all-minilm` model. Both run comfortably on a Pi 4 and are installed/downloaded automatically. A Q/A entry is used only when your question is very similar to its `Q:` line (cosine similarity 0.75+) and contains its key words. If the vector DB can't run, Jarvis falls back to key-word search. A matching Q/A entry has the highest priority: Jarvis speaks its `A:` line directly, without asking the LLM (`direct_answer` in `[rag]`). Plain facts are given to the LLM right next to your question, marked as overriding its own knowledge.

* Facts are text files in the `knowledge/` folder, one fact per paragraph (blank line between facts). The sample `knowledge/facts.md` teaches it that the Green Wall is red: ask "Jarvis… what color is the Green Wall?"
* Add facts on the knowledge page **http://192.168.1.205:8766**, which saves them to `knowledge/added.md`, or in your own file such as `knowledge/my-facts.md`. Changes are picked up immediately, with no restart.
* The page also lets you test a question to see which facts it finds. The debug page shows a **KNOWLEDGE** line for every question.
* For scripts: `curl "http://<pi-ip>:8766/search?q=green+wall"` and `curl -H 'Content-Type: application/json' -d '{"text":"My dog is Rex."}' http://<pi-ip>:8766/add`.
* Settings are in `[rag]` in `config.toml`.

## Pictures: "Take a picture and ..."

* **"Jarvis, take a picture and read it"** reads the text in view (Tesseract OCR, a few seconds). Also "read this", "...and tell me what it says".
* **"Jarvis, take a picture and tell me what you see"** names the things in view (a small SSD MobileNet detector, 80 everyday objects such as people, cups, laptops, chairs, bottles, phones; well under a second on a Pi 4). Also "what do you see?".
* **"Jarvis, take a picture"** does both.

Jarvis answers in a sentence ("I can see a person, a cup and a laptop." / "It says: ..."). Every picture is saved to `logs/pictures` (last 30, with boxes around the objects it found) and shown on the debug page. The camera is opened only for the picture; the microphone keeps working. Settings are in `[vision]` in `config.toml`. Tesseract, OpenCV and the detector install/download automatically. Object detection needs Python 3.11/3.12 (Raspberry Pi OS Bookworm); on newer systems Jarvis still reads text.

## Startup checks

Every time Jarvis starts (by hand or at boot), it first checks that:
* the **C270 webcam microphone** and the **Waveshare USB speaker** are plugged in. It waits up to 60 seconds for them, then stops with a message naming the missing device and the devices it did see. The autostart service tries again every few seconds.
* every model is on the Pi: the Vosk wake-word model, the Whisper speech-to-text model, the Piper voice and the Ollama LLM. Anything missing is downloaded automatically, with progress in the log. This needs internet only the first time.

The models (about 600 MB) aren't in the zip; they're downloaded onto the Pi into the `models` folder and into Ollama.

## Troubleshooting
* **The wake phrase isn't detected**: run `scripts/test_mic.py`. If the speech peak is low, raise `mic_gain` (try 2–4). Speak the phrase clearly, as two words.
* **Recording cuts off early or never stops**: adjust `[recorder] end_silence`, `energy_ratio` or `min_energy`.
* **No sound / `aplay: audio open error: Unknown error 524`**: Jarvis is playing to HDMI with no monitor on. Plug in a USB speaker (picked automatically) or run `aplay -l` and set `output_device`, for example `plughw:CARD=Headphones,DEV=0`.
* **"Invalid sample rate"**: set `[audio] input_rate` to `48000` or `44100`.
* **Slow answers**: use a smaller LLM, or `tiny.en` for speech-to-text. The first answer after boot is slower while the model loads.
* **Pi 4 is slow to answer**: keep `qwen2.5:0.5b` and `tiny.en`, and use a heatsink or fan. The CPU throttles when it gets hot.
* **The service doesn't start at boot**: run `loginctl show-user $USER | grep Linger` (it should say `yes`).

## Project layout
```
jarvis/assistant.py   main loop (wake → record → STT → LLM → TTS)
jarvis/wakeword.py    "Jarvis" wake-word detection
jarvis/recorder.py    voice-activity recording
jarvis/stt.py         faster-whisper / Vosk
jarvis/llm.py         Ollama client with streaming + history
jarvis/tts.py         Piper / eSpeak with a pipelined speech queue
jarvis/audio.py       microphone capture and playback
jarvis/events.py      debug event bus (console, jsonl log, web page)
jarvis/webdebug.py    live debug page on port 8765
install.sh            installer (idempotent) + autostart registration
run.sh                single-instance launcher used by autostart
systemd/jarvis.service, config.toml
```
