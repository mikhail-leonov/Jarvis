#!/usr/bin/env bash
# =============================================================================
#  Jarvis launcher: starts the assistant only if it is not already running.
#
#     ./run.sh               start in the foreground (Ctrl+C to stop)
#     ./run.sh --background  start detached; output goes to logs/jarvis.log
#     ./run.sh --service     used by the autostart service (waits for its turn
#                            instead of exiting if a manual copy is running)
#     ./run.sh status        show whether Jarvis is running
#     ./run.sh stop          stop the copy started by run.sh (or the service)
#     ./run.sh debug         stop the service, run in this terminal with verbose
#                            output (what was heard, transcript, answer, timings),
#                            then restart the service when you press Ctrl+C
#     ./run.sh logs          follow the live output of the running Jarvis
#     ./run.sh enable        make Jarvis start automatically at every boot
#                            (done automatically whenever you run ./run.sh)
#     ./run.sh disable       turn autostart off
# =============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"
LOCK_FILE="$RUNTIME_DIR/jarvis-$(id -u).lock"
PID_FILE="$RUNTIME_DIR/jarvis-$(id -u).pid"
LOG_FILE="$PROJECT_DIR/logs/jarvis.log"
PY="$PROJECT_DIR/.venv/bin/python"
MODE="${1:-foreground}"
shift || true
EXTRA_ARGS=("$@")

running_pid() {
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && grep -q "jarvis" "/proc/$pid/cmdline" 2>/dev/null; then
    echo "$pid"; return 0
  fi
  return 1
}

service_active() { systemctl --user is-active --quiet jarvis 2>/dev/null; }

# ---------- autostart at boot ------------------------------------------------
# A systemd *user* service runs "run.sh --service" at boot. "Linger" makes it start
# without anyone logging in. run.sh checks this on every manual start and repairs it.
SERVICE_FILE="$HOME/.config/systemd/user/jarvis.service"
NO_AUTOSTART="$PROJECT_DIR/.install/no-autostart"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

unit_text() { sed "s#__PROJECT_DIR__#$PROJECT_DIR#g" "$PROJECT_DIR/systemd/jarvis.service"; }
linger_on() { [[ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" == "yes" ]]; }
autostart_ok() {
  [[ -f "$SERVICE_FILE" && "$(cat "$SERVICE_FILE")" == "$(unit_text)" ]] &&
    systemctl --user is-enabled --quiet jarvis 2>/dev/null && linger_on
}

enable_autostart() {
  rm -f "$NO_AUTOSTART"
  chmod +x "$PROJECT_DIR/run.sh"
  mkdir -p "$(dirname "$SERVICE_FILE")"
  if [[ ! -f "$SERVICE_FILE" || "$(cat "$SERVICE_FILE")" != "$(unit_text)" ]]; then
    unit_text > "$SERVICE_FILE"
    systemctl --user daemon-reload
    echo "Autostart: service file written ($SERVICE_FILE)."
  fi
  systemctl --user is-enabled --quiet jarvis 2>/dev/null || {
    systemctl --user enable jarvis >/dev/null 2>&1 && echo "Autostart: service enabled."; }
  if ! linger_on; then
    if [[ -t 0 ]]; then sudo loginctl enable-linger "$USER"
    else sudo -n loginctl enable-linger "$USER" 2>/dev/null; fi
    linger_on && echo "Autostart: linger enabled (starts at boot without login)." ||
      echo "Autostart: could not enable linger. Run once: sudo loginctl enable-linger $USER" >&2
  fi
  autostart_ok && echo "Autostart is ON: Jarvis starts at every boot."
}

ensure_autostart() {
  [[ -f "$NO_AUTOSTART" ]] && return 0
  autostart_ok && return 0
  echo "Autostart is not fully set up; fixing it..."
  enable_autostart || echo "Autostart setup failed; see messages above." >&2
}

case "$MODE" in
  enable)
    enable_autostart || true; exit 0 ;;
  disable)
    mkdir -p "$(dirname "$NO_AUTOSTART")"; touch "$NO_AUTOSTART"
    systemctl --user disable jarvis >/dev/null 2>&1 || true
    echo "Autostart is OFF (Jarvis keeps running until you ./run.sh stop). Turn on again: ./run.sh enable"
    exit 0 ;;
  status)
    if pid="$(running_pid)"; then
      echo "Jarvis is running (PID $pid)$(service_active && echo ', via autostart service')."
    else
      echo "Jarvis is not running."
    fi
    if autostart_ok; then echo "Autostart at boot: ON"
    elif [[ -f "$NO_AUTOSTART" ]]; then echo "Autostart at boot: OFF (./run.sh enable to turn on)"
    else echo "Autostart at boot: not set up (./run.sh enable)"; fi
    exit 0 ;;
  stop)
    if service_active; then
      systemctl --user stop jarvis && echo "Stopped the jarvis service." && exit 0
    fi
    if pid="$(running_pid)"; then
      kill "$pid"
      for _ in {1..20}; do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
      kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
      echo "Stopped Jarvis (PID $pid)."
    else
      echo "Jarvis is not running."
    fi
    exit 0 ;;
  logs)
    if service_active; then
      exec journalctl --user -u jarvis -f -n 50 -o cat
    elif [[ -f "$LOG_FILE" ]]; then
      exec tail -n 50 -f "$LOG_FILE"
    else
      echo "No logs yet (Jarvis is not running as a service and logs/jarvis.log does not exist)."; exit 0
    fi ;;
  debug)
    ensure_autostart
    RESTART_SERVICE=0
    if service_active; then
      echo "Stopping the autostart service while debugging..."
      systemctl --user stop jarvis; RESTART_SERVICE=1
    elif pid="$(running_pid)"; then
      echo "Stopping the background copy (PID $pid)..."; "$0" stop >/dev/null
    fi
    IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
    echo "Debug page: http://${IP:-<pi-ip>}:8765    (Ctrl+C to stop)"
    set +e
    "$0" foreground --debug "${EXTRA_ARGS[@]}"
    set -e
    if (( RESTART_SERVICE )); then
      echo "Restarting the autostart service..."; systemctl --user start jarvis
    fi
    exit 0 ;;
  foreground|--background) ensure_autostart ;;
  --service) ;;
  -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
  *) echo "Unknown option: $MODE (see ./run.sh --help)" >&2; exit 1 ;;
esac

# ---------- pre-flight checks ------------------------------------------------
if [[ ! -x "$PY" ]]; then
  echo "Jarvis is not installed yet. Run ./install.sh first." >&2
  exit 1
fi

# Tesseract (reads text in pictures) comes from apt; install it once if it's missing.
if ! command -v tesseract >/dev/null 2>&1; then
  if [[ -t 0 ]]; then
    echo "Installing tesseract-ocr (reads text in pictures)..."
    sudo apt-get install -y -qq tesseract-ocr || echo "Could not install tesseract-ocr; 'read' pictures won't work." >&2
  else
    echo "tesseract-ocr is missing; run ./run.sh once in a terminal (or ./install.sh) to install it." >&2
  fi
fi

# New Python packages after an update (e.g. sqlite-vec): install them before starting.
REQ_HASH="$(sha256sum requirements.txt | cut -d' ' -f1)"
if [[ "$(cat .install/requirements.sha 2>/dev/null)" != "$REQ_HASH" ]]; then
  echo "requirements.txt changed; installing Python packages..."
  if "$PROJECT_DIR/.venv/bin/pip" install -q -r requirements.txt; then
    mkdir -p .install && echo "$REQ_HASH" > .install/requirements.sha
  else
    echo "Package install failed (no internet?); starting anyway, will retry next start." >&2
  fi
fi

ensure_ollama() {
  curl -sf --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null && return 0
  [[ "$MODE" == "--service" ]] && return 0   # Jarvis itself waits until Ollama is up
  echo "Ollama is not running; starting it..."
  sudo systemctl start ollama 2>/dev/null || echo "Could not start Ollama; Jarvis will keep waiting for it."
}

# ---------- single-instance start --------------------------------------------
if [[ "$MODE" == "--background" ]]; then
  if pid="$(running_pid)"; then
    echo "Jarvis is already running (PID $pid)."; exit 0
  fi
  mkdir -p "$(dirname "$LOG_FILE")"
  [[ -f "$LOG_FILE" && $(stat -c %s "$LOG_FILE") -gt 5000000 ]] && mv -f "$LOG_FILE" "$LOG_FILE.1"
  ensure_ollama
  nohup "$0" foreground >>"$LOG_FILE" 2>&1 &
  sleep 2
  if pid="$(running_pid)"; then
    echo "Jarvis started in the background (PID $pid). Log: $LOG_FILE"
  else
    echo "Jarvis did not start; see $LOG_FILE" >&2; exit 1
  fi
  exit 0
fi

# The lock is held by file descriptor 9 for as long as Jarvis runs, so a second
# start can always tell that one is already active (even after a crash, the
# kernel releases the lock automatically).
exec 9>"$LOCK_FILE"
if [[ "$MODE" == "--service" ]]; then
  if ! flock -n 9; then
    echo "Jarvis is already running (started manually); the service will wait until it stops..."
    flock 9
  fi
else
  if ! flock -n 9; then
    echo "Jarvis is already running (PID $(cat "$PID_FILE" 2>/dev/null || echo '?'))."
    service_active && echo "It runs as the autostart service. Stop it with: ./run.sh stop"
    exit 0
  fi
fi

ensure_ollama
echo $$ > "$PID_FILE"
export PYTHONUNBUFFERED=1
# exec keeps the same PID, so the PID file and lock stay valid for the Python process
exec "$PY" -m jarvis "${EXTRA_ARGS[@]}"
