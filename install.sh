#!/usr/bin/env bash
# =============================================================================
#  Jarvis installer for a fresh Raspberry Pi (Pi 4 / Pi 5) with 64-bit
#  Raspberry Pi OS or Debian (Bookworm / Trixie).
#
#  Safe to run again at any time: every step checks first and skips work that
#  is already done.
#
#  Usage (as your normal user, NOT root):
#     ./install.sh                     # install everything + enable autostart
#     LLM_MODEL=llama3.2:1b ./install.sh   # override the auto-chosen LLM
#     WHISPER_MODEL=base.en ./install.sh   # override the auto-chosen STT model
#     ./install.sh --no-autostart      # install but do not register at boot
#     ./install.sh --uninstall-service # remove the autostart service
# =============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

SERVICE_NAME="jarvis"
SERVICE_FILE="$HOME/.config/systemd/user/$SERVICE_NAME.service"
VENV="$PROJECT_DIR/.venv"
STATE_DIR="$PROJECT_DIR/.install"
VOSK_NAME="vosk-model-small-en-us-0.15"
VOSK_URL="https://alphacephei.com/vosk/models/$VOSK_NAME.zip"
PIPER_VOICE="en_GB-alan-medium"
PIPER_URL="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium"
APT_PACKAGES=(python3 python3-venv python3-dev python3-pip libportaudio2 portaudio19-dev
              alsa-utils espeak-ng unzip curl ca-certificates zstd util-linux)

AUTOSTART=1
for arg in "$@"; do
  case "$arg" in
    --no-autostart) AUTOSTART=0 ;;
    --uninstall-service)
      systemctl --user disable --now "$SERVICE_NAME" 2>/dev/null || true
      rm -f "$SERVICE_FILE"; systemctl --user daemon-reload || true
      echo "Autostart service removed."; exit 0 ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

# ---------- helpers ----------------------------------------------------------
step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
ok()   { printf '    \033[32m✓ %s\033[0m\n' "$*"; }
skip() { printf '    \033[90m• %s (already done)\033[0m\n' "$*"; }
warn() { printf '    \033[33m! %s\033[0m\n' "$*"; }
die()  { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
# This Pi's own settings go to config.local.toml (kept when you copy a new version over).
LOCAL_CFG="config.local.toml"
cfg_get() {  # cfg_get section key  -> value from config.local.toml, else config.toml
  python3 - "$1" "$2" "$LOCAL_CFG" <<'PY'
import sys, tomllib, pathlib
sec, key, local = sys.argv[1:]
for f in (local, "config.toml"):
    p = pathlib.Path(f)
    if p.exists():
        v = tomllib.loads(p.read_text()).get(sec, {}).get(key)
        if v is not None:
            print(v); break
PY
}
cfg_has_local() { [[ -n "$(python3 - "$1" "$2" "$LOCAL_CFG" <<'PY'
import sys, tomllib, pathlib
sec, key, local = sys.argv[1:]
p = pathlib.Path(local)
print(tomllib.loads(p.read_text()).get(sec, {}).get(key, "") if p.exists() else "")
PY
)" ]]; }
cfg_set() {  # cfg_set section key value  -> saved in config.local.toml
  python3 - "$1" "$2" "$3" "$LOCAL_CFG" <<'PY'
import sys, json, tomllib, pathlib
sec, key, val, local = sys.argv[1:]
p = pathlib.Path(local)
data = tomllib.loads(p.read_text()) if p.exists() else {}
data.setdefault(sec, {})[key] = val
out = ["# Settings for this Pi, written by install.sh. They override config.toml",
       "# and are kept when you copy a new version of the project over this folder.", ""]
for s, kv in data.items():
    out.append(f"[{s}]")
    out += [f"{k} = {json.dumps(v)}" for k, v in kv.items()]
    out.append("")
p.write_text("\n".join(out))
PY
}

# ---------- 0. sanity checks -------------------------------------------------
step "Checking system"
[[ $EUID -ne 0 ]] || die "Run as your normal user (e.g. 'jarvis'), not root/sudo. The script uses sudo itself."
sudo -v || die "This user needs sudo rights."

ARCH="$(dpkg --print-architecture)"
[[ "$ARCH" == "arm64" ]] || die "64-bit OS required (found '$ARCH'). Flash 'Raspberry Pi OS (64-bit)' with Raspberry Pi Imager."

PI_MODEL="$(tr -d '\0' </proc/device-tree/model 2>/dev/null || echo unknown)"
RAM_MB="$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)"
. /etc/os-release
ok "$PI_MODEL, ${RAM_MB} MB RAM, $PRETTY_NAME ($ARCH)"

curl -fsS --max-time 10 -o /dev/null https://pypi.org || die "No internet connection (needed for installation only)."
ok "Internet available"
mkdir -p "$STATE_DIR" models/piper models/whisper logs

# ---------- 1. choose models for this hardware (first run only) -------------
step "Choosing models for this hardware"
if ! cfg_has_local llm model || ! cfg_has_local stt whisper_model || [[ -n "${LLM_MODEL:-}" || -n "${WHISPER_MODEL:-}" ]]; then
  if [[ -z "${LLM_MODEL:-}" ]]; then
    if (( RAM_MB >= 3500 )); then LLM_MODEL="qwen2.5:1.5b"; else LLM_MODEL="qwen2.5:0.5b"; fi
    # Pi 4 CPU is ~2-3x slower than Pi 5: prefer the smallest model for snappy answers
    [[ "$PI_MODEL" == *"Pi 4"* ]] && LLM_MODEL="qwen2.5:0.5b"
  fi
  if [[ -z "${WHISPER_MODEL:-}" ]]; then
    [[ "$PI_MODEL" == *"Pi 5"* ]] && WHISPER_MODEL="base.en" || WHISPER_MODEL="tiny.en"
  fi
  cfg_set llm model "$LLM_MODEL"
  cfg_set stt whisper_model "$WHISPER_MODEL"
  ok "LLM: $LLM_MODEL   speech-to-text: $WHISPER_MODEL   (saved to $LOCAL_CFG)"
else
  skip "Using $LOCAL_CFG: LLM $(cfg_get llm model), STT $(cfg_get stt whisper_model)"
fi
LLM_MODEL="$(cfg_get llm model)"
WHISPER_MODEL="$(cfg_get stt whisper_model)"

# ---------- 2. system packages ----------------------------------------------
step "System packages"
MISSING=()
for p in "${APT_PACKAGES[@]}"; do
  dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "install ok installed" || MISSING+=("$p")
done
if ((${#MISSING[@]})); then
  echo "    Installing: ${MISSING[*]}"
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${MISSING[@]}"
  ok "Packages installed"
else
  skip "All packages present"
fi

# ---------- 3. user permissions ----------------------------------------------
step "Audio permissions"
NEED_REBOOT=0
if id -nG "$USER" | grep -qw audio; then
  skip "$USER is in group 'audio'"
else
  sudo usermod -aG audio "$USER"; NEED_REBOOT=1; ok "Added $USER to group 'audio'"
fi

# ---------- 3b. microphone (C270) and speaker (Waveshare USB) ------------------
step "Audio devices"
# Microphone: the C270 webcam. The Waveshare card has its own mic too, so pin the C270.
if arecord -l 2>/dev/null | grep -Eqi "C270|0x825"; then
  cfg_set audio input_device "C270"
  MIC_CARD="$(arecord -l | grep -Ei "C270|0x825" | head -1 | sed -E 's/^card [0-9]+: ([^ ]+) .*/\1/' || true)"
  amixer -c "$MIC_CARD" scontrols 2>/dev/null | sed -E "s/.*'([^']+)'.*/\1/" | while read -r c; do
    amixer -q -c "$MIC_CARD" sset "$c" 100% cap 2>/dev/null || true
  done
  ok "Microphone: C270 webcam (card $MIC_CARD), capture volume 100%"
else
  warn "C270 microphone not found (arecord -l). Plug it in and run ./install.sh again."
fi
# Speaker: the first USB playback card (the C270 has no speaker, so this is the Waveshare).
SPK_CARD="$(aplay -l 2>/dev/null | grep -i '^card .*usb' | grep -Evi 'hdmi|C270|0x825|webcam' | head -1 | sed -E 's/^card [0-9]+: ([^ ]+) .*/\1/' || true)"
if [[ -n "$SPK_CARD" ]]; then
  cfg_set audio output_device "plughw:CARD=$SPK_CARD,DEV=0"
  amixer -c "$SPK_CARD" scontrols 2>/dev/null | sed -E "s/.*'([^']+)'.*/\1/" | while read -r c; do
    amixer -q -c "$SPK_CARD" sset "$c" 90% unmute 2>/dev/null || true
  done
  sudo alsactl store 2>/dev/null || true
  ok "Speaker: USB card $SPK_CARD, volume 90% (saved)"
  speaker-test -D "plughw:CARD=$SPK_CARD,DEV=0" -c 2 -t sine -f 660 -l 1 -p 1 >/dev/null 2>&1 \
    && ok "Played a test tone through the speaker" || warn "Test tone failed on $SPK_CARD"
else
  warn "USB speaker not found (aplay -l). Plug in the Waveshare card and run ./install.sh again."
fi

# ---------- 4. swap (low-RAM boards) -----------------------------------------
step "Swap space"
SWAP_MB="$(awk '/SwapTotal/ {print int($2/1024)}' /proc/meminfo)"
if (( RAM_MB < 6000 && SWAP_MB < 1900 )); then
  if [[ -f /etc/dphys-swapfile ]]; then
    sudo sed -i -E 's/^#?CONF_SWAPSIZE=.*/CONF_SWAPSIZE=2048/' /etc/dphys-swapfile
    sudo dphys-swapfile setup >/dev/null && sudo dphys-swapfile swapon
    ok "Swap increased to 2 GB (dphys-swapfile)"
  elif [[ ! -f /swapfile-jarvis ]]; then
    sudo fallocate -l 2G /swapfile-jarvis && sudo chmod 600 /swapfile-jarvis
    sudo mkswap /swapfile-jarvis >/dev/null && sudo swapon /swapfile-jarvis
    grep -q swapfile-jarvis /etc/fstab || echo '/swapfile-jarvis none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
    ok "Created 2 GB swap file"
  fi
else
  skip "Enough RAM/swap (${RAM_MB} MB RAM, ${SWAP_MB} MB swap)"
fi

# ---------- 5. Python environment -------------------------------------------
step "Python virtual environment"
if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV"; ok "Created .venv"
else
  skip ".venv exists"
fi
REQ_HASH="$(sha256sum requirements.txt | cut -d' ' -f1)"
if [[ "$(cat "$STATE_DIR/requirements.sha" 2>/dev/null)" != "$REQ_HASH" ]] || \
   ! "$VENV/bin/python" -c "import vosk, sounddevice, faster_whisper, piper, requests, numpy" 2>/dev/null; then
  "$VENV/bin/pip" install -q --upgrade pip wheel
  "$VENV/bin/pip" install -q -r requirements.txt
  echo "$REQ_HASH" > "$STATE_DIR/requirements.sha"
  ok "Python packages installed"
else
  skip "Python packages up to date"
fi

# ---------- 6. speech models -------------------------------------------------
step "Speech models"
if [[ -f "models/$VOSK_NAME/am/final.mdl" ]]; then
  skip "Wake-word model $VOSK_NAME"
else
  curl -fL --retry 3 -o /tmp/vosk.zip "$VOSK_URL"
  rm -rf "models/$VOSK_NAME"; unzip -q /tmp/vosk.zip -d models/ && rm -f /tmp/vosk.zip
  ok "Wake-word model $VOSK_NAME"
fi

for ext in onnx onnx.json; do
  f="models/piper/$PIPER_VOICE.$ext"
  if [[ -s "$f" ]]; then skip "Piper voice file $PIPER_VOICE.$ext"
  else curl -fL --retry 3 -o "$f.part" "$PIPER_URL/$PIPER_VOICE.$ext" && mv "$f.part" "$f"; ok "Piper voice $PIPER_VOICE.$ext"; fi
done

if [[ -f "$STATE_DIR/whisper-$WHISPER_MODEL" ]]; then
  skip "Whisper model $WHISPER_MODEL"
else
  "$VENV/bin/python" -c "
from faster_whisper import WhisperModel
WhisperModel('$WHISPER_MODEL', device='cpu', compute_type='int8', download_root='models/whisper')"
  touch "$STATE_DIR/whisper-$WHISPER_MODEL"; ok "Whisper model $WHISPER_MODEL"
fi

# ---------- 7. Ollama + LLM --------------------------------------------------
step "Ollama (local LLM server)"
if command -v ollama >/dev/null 2>&1; then
  skip "Ollama $(ollama --version 2>/dev/null | awk '{print $NF}')"
else
  curl -fsSL https://ollama.com/install.sh | sh
  ok "Ollama installed"
fi
if systemctl is-enabled --quiet ollama 2>/dev/null && systemctl is-active --quiet ollama; then
  skip "Ollama service enabled and running"
else
  sudo systemctl enable --now ollama; ok "Ollama service enabled (starts at boot)"
fi
for _ in {1..30}; do curl -sf http://127.0.0.1:11434/api/tags >/dev/null && break; sleep 2; done
curl -sf http://127.0.0.1:11434/api/tags >/dev/null || die "Ollama did not start (check: sudo journalctl -u ollama)"

if ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx -e "$LLM_MODEL" -e "$LLM_MODEL:latest"; then
  skip "LLM $LLM_MODEL"
else
  echo "    Downloading $LLM_MODEL (may take several minutes)..."
  ollama pull "$LLM_MODEL"; ok "LLM $LLM_MODEL"
fi

# ---------- 8. autostart -----------------------------------------------------
chmod +x "$PROJECT_DIR/run.sh"
if (( AUTOSTART )); then
  step "Autostart at boot"
  # Linger = start this user's services at boot without anyone logging in
  if [[ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" == "yes" ]]; then
    skip "Linger enabled for $USER"
  else
    sudo loginctl enable-linger "$USER"; ok "Linger enabled for $USER"
  fi
  export XDG_RUNTIME_DIR="/run/user/$(id -u)"
  for _ in {1..10}; do [[ -S "$XDG_RUNTIME_DIR/bus" ]] && break; sleep 1; done

  mkdir -p "$(dirname "$SERVICE_FILE")"
  NEW_UNIT="$(sed "s#__PROJECT_DIR__#$PROJECT_DIR#g" systemd/jarvis.service)"
  if [[ -f "$SERVICE_FILE" && "$(cat "$SERVICE_FILE")" == "$NEW_UNIT" ]]; then
    skip "Service file $SERVICE_FILE"
  else
    printf '%s\n' "$NEW_UNIT" > "$SERVICE_FILE"; ok "Service file written"
  fi
  systemctl --user daemon-reload
  if systemctl --user is-enabled --quiet "$SERVICE_NAME"; then
    skip "Service '$SERVICE_NAME' enabled"
  else
    systemctl --user enable "$SERVICE_NAME" >/dev/null; ok "Service '$SERVICE_NAME' enabled"
  fi
fi

touch "$STATE_DIR/installed"

# ---------- done -------------------------------------------------------------
printf '\n\033[1;32m========== Jarvis is installed ==========\033[0m\n'
cat <<EOF
  Test microphone:     .venv/bin/python scripts/test_mic.py
  Start now:           ./run.sh                 (foreground, Ctrl+C to stop)
                       ./run.sh --background    (detached, log in logs/jarvis.log)
  Status / stop:       ./run.sh status | ./run.sh stop
  Service logs:        journalctl --user -u $SERVICE_NAME -f

  Jarvis starts automatically at every boot. Say "Jarvis", wait for the beep, then ask.
EOF
if (( NEED_REBOOT )); then
  printf '\n\033[33m  Reboot once now so the new audio permissions apply:  sudo reboot\033[0m\n'
elif (( AUTOSTART )); then
  systemctl --user restart "$SERVICE_NAME" && echo "  Service started now."
fi
